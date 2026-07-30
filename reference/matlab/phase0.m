function [fid_out]=phase0(fid,phase0)
    fid=squeeze(fid);
    w_max=-9999999999;
    w_range=8;
    phase_final=phase0;
    
    if(0)
    for phase=0:pi/100:2*pi
        fid_temp=fid*exp(i*phase);
        Fid=fftshift(fft(fid_temp));
        %w_area=sum(real(Fid(1027-w_range:1027+w_range)));
        w_area=max(real(Fid(1027-w_range:1027+w_range)));

        if(w_area>w_max)
            phase_final=phase;
            w_max=w_area;
        end


    end
    end
    %phase_final=angle(fid(1));
    fid_out=fid*exp(i*-phase_final);
   % Fid=fftshift(fft(fid_out));
            
    %plot(real(Fid));
    