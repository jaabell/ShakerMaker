      subroutine subfk(mb,stype,src,rcv,
     &  a,b,qa,qb,d,rho,mu,xi,si,
     &  vs,hs,xmax,flip,updn,
     &  nfft,dt,smth,sigma,pmin,pmax,dk,kc,taper,nx,x,t0,tdata,fcut,
     &  ntout)
C     fcut (Hz, 0 = previous behaviour): frequencies above 1.4*fcut are not
C     computed (left zero) and a cosine taper from fcut to 1.4*fcut multiplies
C     the usual filter.
C     The cut is not exact below it: the spectra are on the damped contour
C     w - i sigma, and the trace is multiplied by exp(sigma t) after the
C     inverse FFT over the periodic window. That product spreads the content
C     the cut removes (and the content above 1.4*fcut that is never computed)
C     into every band; the error sits at the start of the trace, in the
C     samples before the first arrival (the tb samples). With sigma 2 and
C     fcut 1.25 x band it is about 5e-3 of the peak there and 1-4e-4 after
C     the arrival; it falls with sigma, with longer windows and with fcut
C     further from the band (1.7e-3 at 2 x band). A taper that starts lower
C     (at the band edge) reduces that peak but moves the error into the top
C     of the band, and the motions compare worse with SW4.
C     ntout: samples of tdata returned (2*nfft = every sample); the leading
C     ntout samples are the same as with the full length.
      implicit none
      include 'constants.h'
      include 'model.h'
      integer i,j,l,nfft,nfft2,nfft3,n,ix,nx
      integer nCom,wc,smth,idx0,flip
      integer jc,je,jtop,ntout,nmax
      real fcut
      real k,omega,dt,dk,dw,sigma,const,phi,hs,xmax,vs
      real dfac,pmin,pmax,kc,taper,filter
      real x(nx),t0(nx)
      real qa(mb),qb(mb),a(mb),b(mb)
      complex w,att,nf,u(3,3)
      real aj0,aj1,aj2,z,tdata(nx,9,ntout)
      complex data(2*nfft)
C     sum is on the heap: with nx distances per call (several slots in one
C     call) an automatic array would overflow the default stack. It holds
C     only the computed band, jtop frequencies (nfft/2 without fcut).
      complex, allocatable :: sum(:,:,:)
C     Bessel factors: the wavenumbers are dk/2 + (i-1)*dk for every frequency,
C     so J0, J1, J2 at z = k*x are evaluated once per (k, x), and the sum over
C     k is a matrix product per chunk of frequencies. Its float32
C     accumulation runs in another order than the scalar sum it replaced:
C     tdata differs from that core by a few 1e-6 of the peak.
      real, allocatable :: bb(:,:,:)
      integer, allocatable :: nkj(:)
      integer mchunk,nchunk,ich,j1,j2,jj,mc,nkc,ir,kblk,kb0,kb1
      real bv0,bv1,bv2,bv3,bv4
      real, allocatable :: ca(:,:),cb(:,:),cc(:,:),cd(:,:),ce(:,:)
      real, allocatable :: ra(:,:),rb(:,:),rc(:,:),rd(:,:),re(:,:)
      complex p0(3),p1(5),p2,q1,q2
      complex ka_local(mb), kb_local(mb) 

      nCom = 3 + 3*stype
      idx0 = 47
C       write(*,*) "mb=", mb
C       write(*,*) "stype=", stype
C       write(*,*) "src=", src
C       write(*,*) "rcv=", rcv
C       write(*,*) "a=", a(1:mb)
C       write(*,*) "b=", b(1:mb)
C       write(*,*) "qa=", qa(1:mb)
C       write(*,*) "qb=", qb(1:mb)
C       write(*,*) "d=", d(1:mb)
C       write(*,*) "rho=", rho(1:mb)
C       write(*,*) "mu=", mu(1:mb)
C       write(*,*) "xi=", xi(1:mb)
C       write(*,*) "si=", si
C       write(*,*) "vs=", vs
C       write(*,*) "hs=", hs
C       write(*,*) "xmax=", xmax
C       write(*,*) "flip=", flip
C       write(*,*) "updn=", updn
C       write(*,*) "nfft=", nfft
C       write(*,*) "dt=", dt
C       write(*,*) "nx=", nx
C       write(*,*) "x=", x(1)
C       write(*,*) "t0=", t0(1)
      !if ((mb.gt.nlay).or.(src.eq.rcv).or.(src.eq.1)) then
      !   write(0,*) 'Check source receiver positions'
      !   call exit(1)
      !endif

C       smth = 2
C       sigma=2
C       pmin=0.0
C       pmax=1.11
C       dk=0.1
C       kc=15
C       taper = 0.5

      nfft2 = nfft/2
      dw = pi2/(nfft*dt)
      sigma = sigma*dw/pi2
      wc = int(nfft2*(1.-taper))
      if (wc .LT. 1) wc=1
      taper = pi/(nfft2-wc+1)
      jtop = nfft2
      jc = nfft2
      je = nfft2
      if (fcut .GT. 0.) then
         jc = int(fcut*nfft*dt) + 1
         je = int(1.4*fcut*nfft*dt) + 1
         if (je .LE. jc) je = jc + 1
         jtop = min(nfft2, je)
      endif

      vs=b(src)
      pmin = pmin/vs
      pmax = pmax/vs
      kc = kc/hs
      dk = dk*pi/xmax
      const = dk/pi2

c***************************************************************
c*************** do wavenumber integration for each frequency
      z = pmax*real(nfft2)*dw/kc
      k = sqrt(z*z+1)
!      write(0,1001)'dk =',dk,'kmax =',kc,'pmax =',pmax
!1001  format(a6,f9.5,a8,f6.2,a8,f6.4,a8,i9)
      kc = kc*kc
      allocate(sum(nx,9,jtop))
C     wavenumber count of every computed frequency and the largest
      allocate(nkj(jtop))
      nmax = 0
      do j=1,jtop
         omega = (j-1)*dw
         k=dk/2
         nkj(j) = int((sqrt(kc+(pmax*omega)**2)-k)/dk)
         if (nkj(j) .GT. nmax) nmax = nkj(j)
      enddo
C     Bessel factors of the wavenumber sum, the same for every frequency:
C     bb(i,ix,1..5) = J0, J1, J2, J1/z, 2 J2/z at z = k_i x_ix, with the limits
C     J1/z -> 1/2 and J2/z -> 0 at z = 0 (receiver above or below the source).
      allocate(bb(max(nmax,1),nx,5))
      k=dk/2
      do i=1,nmax
         do ix=1,nx
            z = k*x(ix)
            call besselFn(z,aj0,aj1,aj2)
            bb(i,ix,1) = aj0
            bb(i,ix,2) = aj1
            bb(i,ix,3) = aj2
            if (abs(z).lt.1.0e-6) then
               bb(i,ix,4) = 0.5
               bb(i,ix,5) = 0.
            else
               bb(i,ix,4) = aj1/z
               bb(i,ix,5) = 2.*aj2/z
            endif
         enddo
         k = k+dk
      enddo
C     The sum over wavenumber is a matrix product per chunk of mchunk
C     frequencies: for every Bessel factor, (kernel coefficients, real and
C     imaginary parts on separate rows) x (wavenumbers) times (wavenumbers) x
C     (distances). Coefficient rows per frequency: J0: u11 u22 u23; J1: u12
C     u13 u21 u32 u33; J2: u31; J1/z: u22+u23; 2 J2/z: u32+u33. Every OpenMP
C     thread allocates 22*mchunk*nmax coefficients and 22*mchunk*nx results,
C     4 bytes each: 88*mchunk*(nmax+nx) bytes, kept within 16 MB (one
C     frequency per chunk when even that does not fit). mchunk does not change
C     the result (every element sums its wavenumbers in the same order).
C     Wavenumber blocks of kblk keep a block of coefficients in cache while it
C     is applied to every distance.
      mchunk = max(1, min(jtop, int(16.0e6/(88.0*(max(nmax,1)+nx)))))
      nchunk = (jtop + mchunk - 1)/mchunk
      kblk = 64
!$OMP PARALLEL DEFAULT(SHARED)
!$OMP& PRIVATE(ich,j1,j2,jj,mc,nkc,j,omega,w,att,i,k,n,ix,u,nf,l,filter,
!$OMP&   phi,ka_local,kb_local,ca,cb,cc,cd,ce,ra,rb,rc,rd,re,ir,p0,p1,p2,q1,q2,
!$OMP&   kb0,kb1,bv0,bv1,bv2,bv3,bv4)
      allocate(ca(6*mchunk,max(nmax,1)),cb(10*mchunk,max(nmax,1)),
     &  cc(2*mchunk,max(nmax,1)),cd(2*mchunk,max(nmax,1)),
     &  ce(2*mchunk,max(nmax,1)))
      allocate(ra(6*mchunk,nx),rb(10*mchunk,nx),rc(2*mchunk,nx),
     &  rd(2*mchunk,nx),re(2*mchunk,nx))
!$OMP DO SCHEDULE(DYNAMIC)
      do ich=1,nchunk
         j1 = (ich-1)*mchunk + 1
         j2 = min(jtop, ich*mchunk)
         mc = j2 - j1 + 1
         nkc = 0
         do j=j1,j2
            if (nkj(j) .GT. nkc) nkc = nkj(j)
         enddo
         ca(:,1:max(nkc,1)) = 0.
         cb(:,1:max(nkc,1)) = 0.
         cc(:,1:max(nkc,1)) = 0.
         cd(:,1:max(nkc,1)) = 0.
         ce(:,1:max(nkc,1)) = 0.
         do j=j1,j2
            jj = j - j1
            omega = (j-1)*dw
            w = cmplx(omega,-sigma)        ! complex frequency
            do i = 1, mb
               att = clog(w/pi2)/pi + cmplx(0.,0.5)                ! A&R, p182
               ka_local(i) = w/(a(i)*(1.+att/qa(i)))
               kb_local(i) = w/(b(i)*(1.+att/qb(i)))
               ka_local(i) = ka_local(i)*ka_local(i)
               kb_local(i) = kb_local(i)*kb_local(i)
            enddo
            k=dk/2
            n = nkj(j)
            do i=1,n               ! k-loop: the kernel only
               call kernel(k,u,mb,stype,src,rcv,updn,ka_local,kb_local,d,rho,mu,xi,si)
               ir = 6*jj
               ca(ir+1,i) = real(u(1,1))
               ca(ir+2,i) = aimag(u(1,1))
               ca(ir+3,i) = real(u(2,2))
               ca(ir+4,i) = aimag(u(2,2))
               ca(ir+5,i) = real(u(2,3))
               ca(ir+6,i) = aimag(u(2,3))
               ir = 10*jj
               cb(ir+1,i) = real(u(1,2))
               cb(ir+2,i) = aimag(u(1,2))
               cb(ir+3,i) = real(u(1,3))
               cb(ir+4,i) = aimag(u(1,3))
               cb(ir+5,i) = real(u(2,1))
               cb(ir+6,i) = aimag(u(2,1))
               cb(ir+7,i) = real(u(3,2))
               cb(ir+8,i) = aimag(u(3,2))
               cb(ir+9,i) = real(u(3,3))
               cb(ir+10,i) = aimag(u(3,3))
               ir = 2*jj
               cc(ir+1,i) = real(u(3,1))
               cc(ir+2,i) = aimag(u(3,1))
               nf = u(2,2)+u(2,3)
               cd(ir+1,i) = real(nf)
               cd(ir+2,i) = aimag(nf)
               nf = u(3,2)+u(3,3)
               ce(ir+1,i) = real(nf)
               ce(ir+2,i) = aimag(nf)
               k = k+dk
            enddo                  ! end of k-loop
         enddo
C        products, wavenumber blocks of kblk in order, so every element is a
C        sum over k in increasing order whatever the number of distances,
C        threads or frequencies per chunk (zero coefficients beyond n(j) add
C        exact zeros): one distance per call gives what it gives in a call
C        with several distances.
         ra(1:6*mc,:) = 0.
         rb(1:10*mc,:) = 0.
         rc(1:2*mc,:) = 0.
         rd(1:2*mc,:) = 0.
         re(1:2*mc,:) = 0.
         do kb0=1,nkc,kblk
            kb1 = min(nkc, kb0+kblk-1)
            do ix=1,nx
C              four wavenumbers per pass, added one after the other (the
C              same order as one at a time)
               do i=kb0,kb1-3,4
                  call fkacc4(ra(1,ix),ca(1,i),6*mchunk,6*mc,bb(i,ix,1))
                  call fkacc4(rb(1,ix),cb(1,i),10*mchunk,10*mc,bb(i,ix,2))
                  call fkacc4(rc(1,ix),cc(1,i),2*mchunk,2*mc,bb(i,ix,3))
                  call fkacc4(rd(1,ix),cd(1,i),2*mchunk,2*mc,bb(i,ix,4))
                  call fkacc4(re(1,ix),ce(1,i),2*mchunk,2*mc,bb(i,ix,5))
               enddo
               do i=kb1-mod(kb1-kb0+1,4)+1,kb1
                  bv0 = bb(i,ix,1)
                  bv1 = bb(i,ix,2)
                  bv2 = bb(i,ix,3)
                  bv3 = bb(i,ix,4)
                  bv4 = bb(i,ix,5)
                  do ir=1,6*mc
                     ra(ir,ix) = ra(ir,ix) + ca(ir,i)*bv0
                  enddo
                  do ir=1,10*mc
                     rb(ir,ix) = rb(ir,ix) + cb(ir,i)*bv1
                  enddo
                  do ir=1,2*mc
                     rc(ir,ix) = rc(ir,ix) + cc(ir,i)*bv2
                     rd(ir,ix) = rd(ir,ix) + cd(ir,i)*bv3
                     re(ir,ix) = re(ir,ix) + ce(ir,i)*bv4
                  enddo
               enddo
            enddo
         enddo
         do j=j1,j2
            jj = j - j1
            omega = (j-1)*dw
            filter = const
            if (j.gt.wc) filter = 0.5*(1.+cos((j-wc)*taper))*filter
            if (j.gt.jc) filter = 0.5*(1.+cos(pi*(j-jc)/(je-jc)))*filter
            do ix=1,nx
               do l=1,3
                  p0(l) = cmplx(ra(6*jj+2*l-1,ix), ra(6*jj+2*l,ix))
               enddo
               do l=1,5
                  p1(l) = cmplx(rb(10*jj+2*l-1,ix), rb(10*jj+2*l,ix))
               enddo
               p2 = cmplx(rc(2*jj+1,ix), rc(2*jj+2,ix))
               q1 = cmplx(rd(2*jj+1,ix), rd(2*jj+2,ix))
               q2 = cmplx(re(2*jj+1,ix), re(2*jj+2,ix))
               sum(ix,1,j) = p0(1)*flip
               sum(ix,2,j) = -p1(1)
               sum(ix,3,j) = -p1(2)
               sum(ix,4,j) = p1(3)*flip
               sum(ix,5,j) = p0(2) - q1
               sum(ix,6,j) = p0(3) - q1
               sum(ix,7,j) = p2*flip
               sum(ix,8,j) = p1(4) - q2
               sum(ix,9,j) = p1(5) - q2
               phi = omega*t0(ix)
               att = filter*cmplx(cos(phi),sin(phi))
               do l=1,nCom
                  sum(ix,l,j) = sum(ix,l,j)*att
               enddo
            enddo
         enddo
      enddo
!$OMP END DO
      deallocate(ca,cb,cc,cd,ce,ra,rb,rc,rd,re)
!$OMP END PARALLEL
c***************************************************************
c*************** extraer sum
C       do ix=1,nx
C          do l=1,nCom
C             do j=1,nfft2
C                spectrum(ix,l,j) = sum(ix,l,j)
C             enddo
C          enddo
C       enddo
c***************************************************************
c*************** do inverse fourier transform
      dt = dt/smth
      nfft = smth*nfft
      nfft3 = nfft/2
      dfac = exp(sigma*dt)
C       write(*,*) "subfk 4"
!$OMP PARALLEL DO DEFAULT(SHARED) 
!$OMP& PRIVATE(ix,l,j,data,z)
!$OMP& SCHEDULE(STATIC)
      do ix=1,nx
         !if ( nfft2.EQ.1 ) then
         !   write(*,'(f5.1,9e11.3)')x(ix),(real(sum(ix,l,1)),l=1,nCom)
         !else
            !iblank = index(fout(ix),' ')
            !fout(ix)(iblank+1:iblank+1) = char(0)
            do l=1,nCom
               do j=1,jtop
                  data(j) = sum(ix,l,j)
               enddo
               do j=jtop+1,nfft3
                  data(j) = 0.
               enddo
               call fftr(data,nfft3,-dt)
               z = exp(sigma*t0(ix)) ! removing damping due sigma. Damping is w.r.t t=0
C                write(*,*) "l=", l, "/(1)"
               do j=1,min(nfft3,(ntout+1)/2)
                  if (2*j-1 .LE. ntout) tdata(ix,l,2*j-1) = real(data(j))*z
                  z = z*dfac
                  if (2*j .LE. ntout) tdata(ix,l,2*j) = aimag(data(j))*z
                  z = z*dfac
               enddo
C                write(*,*) "l=", l, "(2)"
               !fout(ix)(iblank:iblank) = char(idx0+l)
               !call wrtsac0(fout(ix),dt,nfft,t0(ix),x(ix),tdata(ix,l,:))
            enddo
         !endif
      enddo
!$OMP END PARALLEL DO
      nfft=nfft/smth
      deallocate(sum,bb,nkj)
      return 
      end

C     r(1:m) += c(1:m,1)*b(1), then c(:,2)*b(2), c(:,3)*b(3), c(:,4)*b(4), in
C     that order for every element (ldc: leading dimension of c).
      subroutine fkacc4(r,c,ldc,m,b)
      implicit none
      integer ldc,m,i
      real r(m),c(ldc,4),b(4)
      do i=1,m
         r(i) = r(i) + c(i,1)*b(1)
         r(i) = r(i) + c(i,2)*b(2)
         r(i) = r(i) + c(i,3)*b(3)
         r(i) = r(i) + c(i,4)*b(4)
      enddo
      return
      end
