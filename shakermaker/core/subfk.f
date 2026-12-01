      subroutine subfk(mb,stype,src,rcv,
     &  a,b,qa,qb,d,rho,mu,xi,si,
     &  vs,hs,xmax,flip,updn,
     &  nfft,dt,smth,sigma,pmin,pmax,dk,kc,taper,nx,x,t0,tdata,fcut,
     &  ntout)
C     fcut (Hz, 0 = previous behaviour): frequencies above 1.4*fcut are not
C     computed (left zero) and a cosine taper from fcut to 1.4*fcut multiplies
C     the usual filter; below fcut every operation is the same as without it,
C     since every frequency is integrated on its own.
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
C     Bessel table: the wavenumbers are dk/2 + (i-1)*dk for every frequency,
C     so J0, J1, J2 at z = k*x are evaluated once per (k, x) instead of once
C     per (frequency, k, x). The terms below use the stored values in the
C     same operations as before (tdata is bit-identical).
      real, allocatable :: tj0(:,:),tj1(:,:),tj2(:,:),tz(:,:)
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
C     largest wavenumber count over the computed band
      nmax = 0
      do j=1,jtop
         omega = (j-1)*dw
         k=dk/2
         n = int((sqrt(kc+(pmax*omega)**2)-k)/dk)
         if (n .GT. nmax) nmax = n
      enddo
      allocate(tj0(nx,nmax),tj1(nx,nmax),tj2(nx,nmax),tz(nx,nmax))
      k=dk/2
      do i=1,nmax
         do ix=1,nx
            z = k*x(ix)
            call besselFn(z,aj0,aj1,aj2)
            tz(ix,i) = z
            tj0(ix,i) = aj0
            tj1(ix,i) = aj1
            tj2(ix,i) = aj2
         enddo
         k = k+dk
      enddo
      do j=1,jtop
         do ix = 1,nx
            do l =1,nCom
               sum(ix,l,j) = 0.
            enddo
         enddo
      enddo
!$OMP PARALLEL DO DEFAULT(SHARED)
!$OMP& PRIVATE(j,omega,w,att,i,k,n,ix,z,aj0,aj1,aj2,u,nf,l,filter,phi,ka_local,kb_local)
!$OMP& SCHEDULE(DYNAMIC)
C     do j=1,nfft2              ! start frequency loop
      do j=1,jtop               ! start frequency loop (jtop = nfft2 without fcut)
         omega = (j-1)*dw
         w = cmplx(omega,-sigma)        ! complex frequency
         do i = 1, mb
            att = clog(w/pi2)/pi + cmplx(0.,0.5)                ! A&R, p182
C             ka(i) = w/(a(i)*(1.+att/qa(i)))
C             kb(i) = w/(b(i)*(1.+att/qb(i)))
C             ka(i) = ka(i)*ka(i)
C             kb(i) = kb(i)*kb(i)
            ka_local(i) = w/(a(i)*(1.+att/qa(i)))
            kb_local(i) = w/(b(i)*(1.+att/qb(i))) 
            ka_local(i) = ka_local(i)*ka_local(i)
            kb_local(i) = kb_local(i)*kb_local(i)
         enddo
C          !k = omega*pmin + 0.5*dk
         k=dk/2
         n = int((sqrt(kc+(pmax*omega)**2)-k)/dk)
         do i=1,n               ! start k-loop
            call kernel(k,u,mb,stype,src,rcv,updn,ka_local,kb_local,d,rho,mu,xi,si)
            do ix=1,nx
               z = tz(ix,i)
               aj0 = tj0(ix,i)
               aj1 = tj1(ix,i)
               aj2 = tj2(ix,i)
c n=0
               sum(ix,1,j) = sum(ix,1,j) + u(1,1)*aj0*flip
               sum(ix,2,j) = sum(ix,2,j) - u(1,2)*aj1
               sum(ix,3,j) = sum(ix,3,j) - u(1,3)*aj1
c n=1
c              aj1/z has a removable singularity at z=0 (receiver directly
c              above/below the source): lim(z->0) J1(z)/z = 1/2. Without this,
c              0/0 (both aj1 and z vanish exactly at z=0) yields NaN that
c              contaminates the whole radial/tangential spectrum.
               if (abs(z).lt.1.0e-6) then
                  nf = 0.5*(u(2,2)+u(2,3))
               else
                  nf =    (u(2,2)+u(2,3))*aj1/z
               endif
               sum(ix,4,j) = sum(ix,4,j) + u(2,1)*aj1*flip
               sum(ix,5,j) = sum(ix,5,j) + u(2,2)*aj0 - nf
               sum(ix,6,j) = sum(ix,6,j) + u(2,3)*aj0 - nf
c n=2
c              lim(z->0) J2(z)/z = 0 (same removable singularity as above).
               if (abs(z).lt.1.0e-6) then
                  nf = (0.,0.)
               else
                  nf = 2.*(u(3,2)+u(3,3))*aj2/z
               endif
               sum(ix,7,j) = sum(ix,7,j) + u(3,1)*aj2*flip
               sum(ix,8,j) = sum(ix,8,j) + u(3,2)*aj1 - nf
               sum(ix,9,j) = sum(ix,9,j) + u(3,3)*aj1 - nf
            enddo
            k = k+dk
         enddo                  ! end of k-loop
         filter = const
         if (j.gt.wc) filter = 0.5*(1.+cos((j-wc)*taper))*filter
         if (j.gt.jc) filter = 0.5*(1.+cos(pi*(j-jc)/(je-jc)))*filter
         do ix=1,nx
            phi = omega*t0(ix)
            att = filter*cmplx(cos(phi),sin(phi))
            do l=1,nCom
               sum(ix,l,j) = sum(ix,l,j)*att
            enddo
         enddo
      enddo                     ! end of freqency loop
!$OMP END PARALLEL DO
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
      deallocate(sum,tj0,tj1,tj2,tz)
      return 
      end