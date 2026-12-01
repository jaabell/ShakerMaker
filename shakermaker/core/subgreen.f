C     xmaxin (optional, 0 = previous behaviour): distance (km) that sets the
C     wavenumber step dk*pi/xmax when larger than every x and than hstot, so
C     that calls for different distances of one (zs, zr) share one k grid.
C     ntout (optional, default 2*nfft): samples of tdata returned, the leading
C     ones of the full trace; zz, ee, nn keep 2*nfft samples, zero after ntout.
      subroutine subgreen(mb,src,rcv,stype,updn,d,a,b,rho,qa,qb,
     & dt,nfft,tb,nx,sigma,smth,wc1,wc2,pmin,pmax,dk,
     & kc,taper,x,pf,df,lf,tdata,sx,sy,rx,ry,
     & zz,ee,nn,t0,xmaxin,fcutin,ntout)
      IMPLICIT NONE
      include 'constants.h'
      include 'model.h'
      integer i,j,nfft,ix,nx,ntout
      integer nCom,wc1,wc2,tb,smth,idx0,flip
      real dt,dk,sigma,hs,xmax,vs,taper
      real hsmin,hstot
      parameter(hsmin=0.05)
      real pmin,pmax,kc
      real qa(mb),qb(mb),a(mb),b(mb),x(nx),t0(nx)
      real tdata(nx,9,ntout)
      real tt0
      real zz(2*nfft),ee(2*nfft),nn(2*nfft)
      real pf,df,lf,sx,sy,rx,ry
      real xmaxin
      real fcutin

c
c***************************************************************
c input velocity model
      nCom = 3 + 3*stype
      idx0 = 47
      if (stype.eq.0) idx0 = 96

      flip = 1
      if ( rcv.GT.src ) then    ! flip the model so rcv is above src
         flip = -1
         src = mb - src + 2
         rcv = mb - rcv + 2
      endif

C     Previous form, kept for reference (hs = total model thickness):
C     hs = 0.
      hstot = 0.
      do i = 1, mb
         if (b(i).lt.epsilon) b(i) = epsilon
         mu(i) = rho(i)*b(i)*b(i)
         xi(i) = b(i)*b(i)/(a(i)*a(i))
C        hs    = hs + d(i)
         hstot = hstot + d(i)
      enddo
      if (flip.lt.0) then
C        Previous form, kept for reference:
C        d=d(mb:1:-1)
C        a=a(mb:1:-1)
C        b=b(mb:1:-1)
C        qa=qa(mb:1:-1)
C        qb=qb(mb:1:-1)
C        rho=rho(mb:1:-1)
C        mu=mu(mb:1:-1)
C        xi=xi(mb:1:-1)
C        Reverse only the first mb layers. d, rho, mu and xi are
C        declared with nlay elements in model.h, so the whole-array
C        assignment wrote past the end of the model (segfault when the
C        receiver is below the source).
         d(1:mb)=d(mb:1:-1)
         a(1:mb)=a(mb:1:-1)
         b(1:mb)=b(mb:1:-1)
         qa(1:mb)=qa(mb:1:-1)
         qb(1:mb)=qb(mb:1:-1)
         rho(1:mb)=rho(mb:1:-1)
         mu(1:mb)=mu(mb:1:-1)
         xi(1:mb)=xi(mb:1:-1)
      endif
C     hs used to be the total model thickness (hstot). It is now the
C     source-receiver depth separation, as in fk.f: the layers between the
C     receiver interface (rcv) and the source interface (src), after the
C     flip so that rcv < src. subfk cuts the wavenumber integral at kc/hs,
C     so the cut now grows when the receiver is close to the source depth.
C     hs is kept >= hsmin (50 m) so that a receiver very close to the
C     source depth does not make the cut unbounded. A receiver at the
C     source depth (src = rcv, not allowed in fk.f) keeps the previous
C     hs = hstot: there the kernels do not decay with k and no cut
C     converges. The wavenumber step still uses xmax = max(hstot, x) as
C     before, so dk does not change.
      hs = 0.
      do i = rcv, src-1
         hs = hs + d(i)
      enddo
      if (hs.lt.hsmin) hs = hsmin
      if (src.eq.rcv) hs = hstot
      vs = b(src)

C       write(*,*)"source"

      call source(stype, xi(src), mu(src), si, flip)

C       sigma = 2
C       smth = 1
C       wc1 = 1
C       wc2 = 1
C       pmin = 0.0
C       pmax = 1.0
C       dk = 0.1
C       kc = 15.0

c input distance ranges
C       write(*,*)"dist"
C     Previous form, kept for reference:
C     xmax = hs
      xmax = hstot
      do ix=1,nx
        call subtrav(mb,a,d,src,rcv,x(ix),tt0)
        t0(ix)=tt0
        if (xmax .LT. x(ix)) xmax=x(ix)
C         if (xmax .LT. x(ix)) xmax=hs
C         if (xmax .LT. x(ix)) xmax=x(ix)+hs ! OJO!!!
        t0(ix) = t0(ix)-tb*dt
      enddo
      if (xmaxin .GT. xmax) xmax = xmaxin
C       write(*,*) "xmax=", xmax
      call subfk(mb,stype,src,rcv,a,b,qa,qb,d,rho,mu,xi,si,
     &  vs,hs,xmax,flip,updn,
     &  nfft,dt,smth,sigma,pmin,pmax,dk,kc,taper,nx,x,t0,tdata,fcutin,
     &  ntout)
C       write(*,*)"pre-subfocal"
C       do i=1,2*nt
C         write(*,*) i, tdata(j,1,i)
C       enddo
C       write(*,*)"subfocal"
      j = 1
C       call subfocal(pf,df,lf,tdata,j,sx,sy,sz,rx,ry,rz,zz,ee,nn)
      call subfocal(pf,df,lf,tdata,j,nx,ntout,
     &  sx,sy,rx,ry,zz,ee,nn)
      do i = ntout+1, 2*nfft
         zz(i) = 0.
         ee(i) = 0.
         nn(i) = 0.
      enddo
C       write(*,*)"donesies"
      return

      end
