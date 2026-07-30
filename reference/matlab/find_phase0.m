function phase_final=find_phase(fid)
    fid=squeeze(fid);
    w_max=-9999999999;
    w_range=8;
    phase_final=0;
    area_min=1e30;
    area_max=-1e30;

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
    
           phase_init=angle(fid(1));
    
    
     if(0)
    for phase=-40:1:40
        phase_temp=phase*pi/180+phase_init;
        fid_temp=fid*exp(i*phase_temp);
        %Fid=fftshift(fft(fid_temp));
        %w_area=sum(real(Fid(1027-w_range:1027+w_range)));
        %imag_area=abs(sum(imag(fid_temp)));
        %imag_area=sum(abs(imag(fid_temp)));
        imag_area=abs(imag(fid_temp(1)));

        if(imag_area<area_min)
            phase_final=phase_temp;
            area_min=imag_area;
        end


    end
    end
      if(0)
    for phase=-40:1:40
        phase_temp=phase*pi/180+phase_init;
        fid_temp=fid*exp(i*phase_temp);
        %Fid=fftshift(fft(fid_temp));
        %w_area=sum(real(Fid(1027-w_range:1027+w_range)));
        %imag_area=abs(sum(imag(fid_temp)));
        real_area=sum(real(fid_temp));
        %real_area=real(fid_temp(1));

        if(real_area>area_max)
            phase_final=phase_temp;
            area_max=real_area;
        end


    end
    end   
    
    
    phase_final=angle(fid(1));
   
    
    
    %fid_out=fid*exp(i*-phase_final);
   % Fid=fftshift(fft(fid_out));
            
    %plot(real(Fid));
    