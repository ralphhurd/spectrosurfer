function [csi_3d_lcmodel csi_3d]=recon_slaser_csi_lcmodel_snr_fwhm_piglet_siam(mrsi_path, mrsi_file, matrix_size, out_col_start,out_col_end,out_row_start,out_row_end)

if(nargin==3)
    out_col_start=10
    out_col_end=24
    out_row_start=12
    out_row_end=22
elseif(nargin==7)
    out_col_start
    out_col_end
    out_row_start
    out_row_end
else
    disp('number of parameters wrong')
    asdf
end
%asdf
show_ps=0;
use_2x=0;
use_fermi=1;
coil_weight_method=2;
pfile=[mrsi_path mrsi_file];
grid_shift_x=0;
grid_shift_y=0;
lr_shift=-1;
%pfile='P07680.7';

interval=20;
matrix_center=matrix_size/2+1;
%fx=abs([1:matrix_size]-matrix_center)
%fx=fx(:)
fermi_cutoff=matrix_size/4
kt=2
%wfile='P67072.7';
%pfile='P63488.7';

   command=['printraw ' pfile ' |grep "total header"'];
%command=['printraw ' pfile ' |grep ctr'];
[t,s]=unix(command);
header_length=str2num(s(end-7:end))
   

%header_length=228020;
    
%pfile='P63488.7';
fid=fopen(pfile,'r');
%fseek(fid,145908+3880,-1);

fseek(fid,header_length,-1);
data=fread(fid,'long');
indexr=1:2:length(data);
indexi=2:2:length(data);
data_r=data(indexr);
data_i=data(indexi);
data_c=data_r+i*data_i;

size(data_c);
if(0)
figure
plot(abs(data_c(1:end/32)))
length(data_c)/(32*4096)
end
coil_num=16
if(length(data_c)/(coil_num*4096)-1~=matrix_size*matrix_size)
    disp('something is wrong')
    asdf
end
%x=1
%adsf
fid_4d(matrix_size,matrix_size,4096,coil_num)=0;
%fid_4d_2x(16*2,16*2,4096,32)=0;
    
for coil=1:coil_num
    for ky=1:matrix_size
            if(use_fermi==1)
                fermi_y=abs(matrix_size+1-ky-matrix_center);
                fermi_weight_y=1./(1+exp(fermi_y-fermi_cutoff)/kt);
            else
                fermi_weight_y=1;
            end
        for kx=1:matrix_size
            if(use_fermi==1)
                fermi_x=abs(kx-matrix_center);
                fermi_weight_x=1./(1+exp(fermi_x-fermi_cutoff)/kt);
            else
                fermi_weight_x=1;
            end
            
             fid_4d(kx,matrix_size+1-ky,:,coil)=fermi_weight_x*fermi_weight_y*data_c((coil-1)*(matrix_size*matrix_size+1)*2048*2+(ky-1)*matrix_size*2048*2+kx*2048*2+1:(coil-1)*(matrix_size*matrix_size+1)*2048*2+(ky-1)*matrix_size*2048*2+(kx+1)*2048*2);
                       
            %fid_4d(kx,matrix_size+1-ky,:,coil)=data_c((coil-1)*(matrix_size*matrix_size+1)*2048*2+(ky-1)*matrix_size*2048*2+kx*2048*2+1:(coil-1)*(matrix_size*matrix_size+1)*2048*2+(ky-1)*matrix_size*2048*2+(kx+1)*2048*2);
            %fid_4d_2x(kx,17-ky,:,coil)=data_c((coil-1)*257*2048*2+(ky-1)*16*2048*2+kx*2048*2+1:(coil-1)*257*2048*2+(ky-1)*16*2048*2+(kx+1)*2048*2);

            % fid_4d(kx,ky,:,coil)=squeeze(fid_4d(kx,ky,:,coil)).*gau;
        end
    end
end
  %fid_4d=ifftshift(fid_4d,1);
  %fid_4d=ifftshift(fid_4d,2);

   csi_4d_1=fft(fid_4d,[],1);
   %csi_4d_2x_1=fft(fid_4d_2x,[],1);
   x=1
   csi_4d_2=fft(csi_4d_1,[],2);
   csi_4d_2=fftshift(csi_4d_2,2);
   %csi_4d_2x_2=fft(csi_4d_2x_1,[],2);
    x=2
   
   csi_4d_3=fft(csi_4d_2,[],3);
   %csi_4d_2x_3=fft(csi_4d_2x_2,[],3);
   x=3
   csi_4d_4=fftshift(csi_4d_3,3);
   %csi_4d_2x_4=fftshift(csi_4d_2x_3,3);
%plot(abs(squeeze(csi_4d_4(1,1,:,10))))
%figure
%plot(abs(squeeze(csi_4d_4(8,8,:,10))))
if(0)
figure
col_start=1
col_end=16
row_start=1
row_end=16
n_col=col_end-col_start+1
n_row=row_end-row_start+1

    for row=row_start:row_end
        for col=col_start:col_end
    %figure
subplot(n_row,n_col,n_col*(row-row_start)+col-col_start+1)
plot(abs(squeeze(csi_4d_4(row,col,2100:2700,10))))
title([num2str(col) num2str(row)])
    end
    end
asdf
x=4
end


%csi_4d=ifftshift(csi_4d_4,1);
csi_4d=csi_4d_4;
csi_4d_fid=csi_4d_2;
csi_3d=zeros(matrix_size,matrix_size,2048*2);
csi_3d_fid=zeros(matrix_size,matrix_size,2048*2);

if(use_2x==0)
    for y=1:matrix_size
   % for y=7:7
        y
        for x=1:matrix_size
        %for x = 7:7    
            w_sum=0;
            naa_sum=0;
            mag_first_point_sum=0;
            for coil=1:coil_num
                %plot(squeeze(abs(csi_4d(y,x,:,coil))))
                [w_max,w_max_index]=max(abs(csi_4d(y,x,:,coil)));
                if(coil_weight_method==2)
                    mag_first_point=abs(squeeze(csi_4d_fid(y,x,1,coil))); 
                else
                    mag_first_point=1;
                end
                %if(w_max_index<10)
                %    figure
                %    plot(squeeze(abs(csi_4d(y,x,:,coil))))
                %end
                if(coil_weight_method==0)
                    if(w_max_index>1200*2||w_max_index<800*2)
                        w_max_index=1024*2+1;
                    end
                
                    w_area=sum(abs(csi_4d(y,x,w_max_index-interval:w_max_index+interval,coil)));

                else
                    w_area=1;
                end
                w_sum=w_sum+w_area*w_area;
                if(coil_weight_method==1)
                    [naa_area naa_height naa_snr]=find_naa_area(squeeze(csi_4d_fid(y,x,:,coil)),5000);
                else
                    naa_snr=1;
                end
                naa_sum=naa_sum+naa_snr*naa_snr;
 
                    
                    mag_first_point_sum=mag_first_point_sum+mag_first_point*mag_first_point;  
                
                    
                 p0=find_phase0(squeeze(csi_4d_fid(y,x,:,coil)));
                 fid_phased=phase0(squeeze(csi_4d_fid(y,x,:,coil)),p0);
                 spec_phased=fftshift(fft(fid_phased));
                 
                 %spec_phased=phasing(squeeze(csi_4d(y,x,:,coil)));
                
                
                %spec_phased=squeeze(csi_4d(y,x,:,coil));
                
                %csi_3d(y,x,:)=csi_3d(y,x,:)+squeeze(csi_4d(y,x,:,coil));
                %figure
                %plot(real(squeeze(csi_4d(y,x,:,coil))));
                %csi_3d(y,x,:)=csi_3d(y,x,:)+w_area*csi_4d(y,x,:,coil);
               % size(csi_3d(y,x,:))
               % size(spec_phased)
               % size(squeeze(csi_4d(y,x,:,coil)))
               if(coil_weight_method==0)
                csi_3d(y,x,:)=squeeze(csi_3d(y,x,:))+w_area*w_area*spec_phased;
                csi_3d_fid(y,x,:)=squeeze(csi_3d_fid(y,x,:))+w_area*w_area*fid_phased;

               elseif(coil_weight_method==1)
                csi_3d(y,x,:)=squeeze(csi_3d(y,x,:))+naa_snr*naa_snr*spec_phased;
                csi_3d_fid(y,x,:)=squeeze(csi_3d_fid(y,x,:))+naa_snr*naa_snr*fid_phased;
                   else
                csi_3d(y,x,:)=squeeze(csi_3d(y,x,:))+mag_first_point*mag_first_point*spec_phased;
                csi_3d_fid(y,x,:)=squeeze(csi_3d_fid(y,x,:))+mag_first_point*mag_first_point*fid_phased;
                %csi_3d(y,x,:)=squeeze(csi_3d(y,x,:))+naa_snr*spec_phased;

               end
            end
            %figure
            % plot(real(squeeze(csi_3d(y,x,:)))/w_sum);
             
            %title('combined real');
            
             %figure
             %plot(abs(squeeze(csi_3d(y,x,:)))/w_sum);
             
            %title('combined abs');           
            
            %saf
            if(coil_weight_method==0)
            csi_3d(y,x,:)=csi_3d(y,x,:)/w_sum;
            csi_3d_fid(y,x,:)=csi_3d_fid(y,x,:)/w_sum;

            elseif(coil_weight_method==1)
            csi_3d(y,x,:)=csi_3d(y,x,:)/naa_sum;
            csi_3d_fid(y,x,:)=csi_3d_fid(y,x,:)/naa_sum;
            else
            csi_3d(y,x,:)=csi_3d(y,x,:)/mag_first_point_sum;
            csi_3d_fid(y,x,:)=csi_3d_fid(y,x,:)/mag_first_point_sum;                
                
                
            end
            
            %noise_std=std(real(squeeze(csi_3d(y,x,3500:3700))))
            %[w_ref_max,w_ref_max_index]=max(abs(w_3d(y,x,:)));
            %w_ref_area=sum(abs(w_3d(y,x,w_ref_max_index-interval:w_ref_max_index+interval)));   
            
            
            %csi_3d(y,x,:)=csi_3d(y,x,:)/w_ref_area*1e10;

            %if(1)
            %if(w_ref_area>w_ref_area_max/3)
            %    csi_3d(y,x,:)=csi_3d(y,x,:)/w_ref_area*1e10;
            %else
            %    csi_3d(y,x,:)=0;
            %end
            %end
        end
    end
    %csi_3d=flipdim(csi_3d,1);
    %csi_3d=flipdim(csi_3d,2);

%csi_3d=fftshift(csi_3d,1);
%csi_3d=fftshift(csi_3d,2);
%csi_3d=fftshift(csi_3d,3);
end
if(0)
row=7;
col=9;
figure
plot(real(squeeze(csi_3d(row,col,2100:2700))))
title([num2str(col) num2str(row)])
asdf
end

if(1)
naa_range=2300:2600;
plot_range=2081:2700;
noise_range=3700:4000;
naa_max_all=-99999;
snr_max=-99999;
if(1)
%figure
col_start=1
col_end=matrix_size
row_start=1
row_end=matrix_size
n_col=col_end-col_start+1
n_row=row_end-row_start+1

    for row=row_start:row_end
        for col=col_start:col_end
    %figure
%subplot(n_row,n_col,n_col*(row-row_start)+col-col_start+1)
%noise_var=std(real(squeeze(csi_3d(row,col,3500:3700))));
naa_max=max(real(squeeze(csi_3d(row,col,naa_range))));
noise_std=std(real(squeeze(csi_3d(row,col,noise_range))));
snr=naa_max/noise_std;
if(naa_max_all<naa_max)
    naa_max_all=naa_max;
end
if(snr_max<snr)
    snr_max=snr;
    noise_std_at_snr_max=noise_std;
end
    end
    end
 %   sgtitle(mrsi_file);
end
csi_3d_noise_scaled=zeros(size(csi_3d));

if(1)
%figure
col_start=1
col_end=matrix_size
row_start=1
row_end=matrix_size
n_col=col_end-col_start+1
n_row=row_end-row_start+1

    for row=row_start:row_end
        for col=col_start:col_end
    %figure
%subplot(n_row,n_col,n_col*(row-row_start)+col-col_start+1)
%noise_var=std(real(squeeze(csi_3d(row,col,3500:3700))));
%naa_max=max(real(squeeze(csi_3d(row,col,naa_range))));
noise_std=std(real(squeeze(csi_3d(row,col,noise_range))));
voxel_scale=noise_std_at_snr_max/noise_std;
csi_3d_noise_scaled(row,col,:)=csi_3d(row,col,:)*voxel_scale;

%plot(real(squeeze(csi_3d(row,col,2100:2700))),'k');
%set(gca,'YLim',[-5*noise_var 80*noise_var]);
%set(gca,'YTickLabel',[]);
%set(gca,'XTickLabel',[]);
%axis square
%set(gcf,'Color','w');
%title([num2str(col) num2str(row)])
    end
    end
 %   sgtitle(mrsi_file);
end

csi_3d=csi_3d_noise_scaled;


if(1)
%figure
col_start=1
col_end=matrix_size
row_start=1
row_end=matrix_size
n_col=col_end-col_start+1
n_row=row_end-row_start+1

    for row=row_start:row_end
        for col=col_start:col_end
    %figure
%subplot(n_row,n_col,n_col*(row-row_start)+col-col_start+1)
%noise_var=std(real(squeeze(csi_3d(row,col,3500:3700))));
naa_max=max(real(squeeze(csi_3d(row,col,naa_range))));
%noise_std=std(real(squeeze(csi_3d(row,coloise_range))));
if(naa_max_all<naa_max)
    naa_max_all=naa_max;
end
%if(snr_max<snr)
%    snr_max=snr;
%    noise_std_at_snr_max=noise_std;
%end
    end
    end
 %   sgtitle(mrsi_file);
end



grid_x_length=length(plot_range)
grid_y_length=grid_x_length;
scale_y=grid_y_length/naa_max_all/1.2
%asdf
grid_x_size=matrix_size;
grid_y_size=matrix_size;
row_line=zeros(1,grid_x_size*grid_x_length);
col_line=zeros(1,grid_y_size*grid_y_length);

figure
for(grid_x_index=2:grid_x_size)
    plot((grid_x_index-1)*grid_x_length+col_line,1:grid_y_size*grid_y_length,'k');

    %plot(repmat((grid_x_index-1)*grid_x_length+0,(grid_y_size*grid_y_length)),1:grid_y_size*grid_y_length,'k');
    hold on

end


    for(grid_y_index=2:grid_y_size)

            plot(1:grid_x_size*grid_x_length,(grid_y_index-1)*grid_y_length+row_line,'k');

    %plot(1:grid_x_size*grid_x_length,repmat((grid_y_index-1)*grid_y_length+0,grid_x_length*grid_x_size),'k');
    hold on

    end

        for row=row_start:row_end
        for col=col_start:col_end
    %figure
%subplot(n_row,n_col,n_col*(row-row_start)+col-col_start+1)
%noise_var=std(real(squeeze(csi_3d(row,col,3500:3700))));
%naa_max=max(real(squeeze(csi_3d(row,col,2100:2700))));
%if(naa_max_all<naa_max)
%    naa_max_all=naa_max;
%end
%
% 
%row

x_index_offset=(col-1)*grid_x_length;
y_index_offset=(matrix_size-row)*grid_y_length+round(grid_y_length/10);

plot(x_index_offset+[1:length(plot_range)], y_index_offset+scale_y*real(squeeze(csi_3d(row,col,plot_range))),'k');
%col
hold on
%asdf

%title([num2str(col) num2str(row)])
    end
    end
set(gca,'YLim',[1 grid_y_size*grid_y_length]);
set(gca,'XLim',[1 grid_x_size*grid_x_length]);

set(gca,'YTickLabel',[]);
set(gca,'XTickLabel',[]);
%axis square
set(gcf,'Color','w');
title('Full grid before interpolation')
end
    fid_3d_2x=zeros(16*2,16*2,4096);
    csi_3d_fid_1=fft(csi_3d_fid,[],1);
        csi_3d_fid_2=fft(csi_3d_fid_1,[],2);
    fid_3d_2x(1:matrix_size/2,1:matrix_size/2,:)=csi_3d_fid_2(1:matrix_size/2,1:matrix_size/2,:);
    fid_3d_2x(33-matrix_size/2:32,1:matrix_size/2,:)=csi_3d_fid_2(matrix_size/2+1:matrix_size,1:matrix_size/2,:);
    fid_3d_2x(1:matrix_size/2,33-matrix_size/2:32,:)=csi_3d_fid_2(1:matrix_size/2,matrix_size/2+1:matrix_size,:);
    fid_3d_2x(33-matrix_size/2:32,33-matrix_size/2:32,:)=csi_3d_fid_2(matrix_size/2+1:matrix_size,matrix_size/2+1:matrix_size,:);
    csi_3d_2x_1=ifft(fid_3d_2x,[],1);
    csi_3d_2x_fid=ifft(csi_3d_2x_1,[],2);
    csi_3d_2x=fftshift(fft(csi_3d_2x_fid,[],3),3);
   %csi_4d_2x_3=fft(csi_4d_2x_2,[],3);
   %x=3
   %csi_4d_4=fftshift(csi_4d_3,3);

   
   if(0)
    figure
col_start=1
col_end=32
row_start=1
row_end=32
n_col=col_end-col_start+1
n_row=row_end-row_start+1

    for row=row_start:row_end
        for col=col_start:col_end
    %figure
subplot(n_row,n_col,n_col*(row-row_start)+col-col_start+1);
noise_var=std(real(squeeze(csi_3d_2x(row,col,3500:3700))));

plot(real(squeeze(csi_3d_2x(row,col,2100:2700))),'k');
set(gca,'YLim',[-5*noise_var 40*noise_var]);
set(gca,'YTickLabel',[]);
set(gca,'XTickLabel',[]);
%axis square
set(gcf,'Color','w');
title([num2str(col) num2str(row)])
    end
    end
   end
   if(0)
    out_col_start=16;
    out_col_end=17;
    out_row_start=17;
    out_row_end=17;
   end






       out_col_start
    out_col_end
    out_row_start
    out_row_end



if(1)
naa_range=2300:2600;
plot_range=2081:2700;
naa_max_all=-99999;
if(1)
%figure
col_start=1
col_end=out_col_end-out_col_start+1;
row_start=1
row_end=out_row_end-out_row_start+1;
n_col=col_end-col_start+1
n_row=row_end-row_start+1

    for row=row_start:row_end
        for col=col_start:col_end
    %figure
%subplot(n_row,n_col,n_col*(row-row_start)+col-col_start+1)
%noise_var=std(real(squeeze(csi_3d(row,col,3500:3700))));
naa_max=max(real(squeeze(csi_3d_2x(row+out_row_start-1,col+out_col_start-1,naa_range))));
if(naa_max_all<naa_max)
    naa_max_all=naa_max;
end
%plot(real(squeeze(csi_3d(row,col,2100:2700))),'k');
%set(gca,'YLim',[-5*noise_var 80*noise_var]);
%set(gca,'YTickLabel',[]);
%set(gca,'XTickLabel',[]);
%axis square
%set(gcf,'Color','w');
%title([num2str(col) num2str(row)])
    end
    end
 %   sgtitle(mrsi_file);
end



grid_x_length=length(plot_range)
grid_y_length=grid_x_length;
scale_y=grid_y_length/naa_max_all/1.2
%asdf
grid_x_size=out_col_end-out_col_start+1;
grid_y_size=out_row_end-out_row_start+1;
row_line=zeros(1,grid_x_size*grid_x_length);
col_line=zeros(1,grid_y_size*grid_y_length);

figure
for(grid_x_index=2:grid_x_size)
    plot((grid_x_index-1)*grid_x_length+col_line,1:grid_y_size*grid_y_length,'k');

    %plot(repmat((grid_x_index-1)*grid_x_length+0,(grid_y_size*grid_y_length)),1:grid_y_size*grid_y_length,'k');
    hold on

end


    for(grid_y_index=2:grid_y_size)

            plot(1:grid_x_size*grid_x_length,(grid_y_index-1)*grid_y_length+row_line,'k');

    %plot(1:grid_x_size*grid_x_length,repmat((grid_y_index-1)*grid_y_length+0,grid_x_length*grid_x_size),'k');
    hold on

    end

        for row=row_start:row_end
        for col=col_start:col_end
    %figure
%subplot(n_row,n_col,n_col*(row-row_start)+col-col_start+1)
%noise_var=std(real(squeeze(csi_3d(row,col,3500:3700))));
%naa_max=max(real(squeeze(csi_3d(row,col,2100:2700))));
%if(naa_max_all<naa_max)
%    naa_max_all=naa_max;
%end
%
% 
%row

x_index_offset=(col-1)*grid_x_length;
y_index_offset=(out_row_end-out_row_start+1-row)*grid_y_length+round(grid_y_length/10);

plot(x_index_offset+[1:length(plot_range)], y_index_offset+scale_y*real(squeeze(csi_3d_2x(row+out_row_start-1,col+out_col_start-1,plot_range))),'k');
%col
hold on
%asdf

%title([num2str(col) num2str(row)])
    end
    end
set(gca,'YLim',[1 grid_y_size*grid_y_length]);
set(gca,'XLim',[1 grid_x_size*grid_x_length]);

set(gca,'YTickLabel',[]);
set(gca,'XTickLabel',[]);
%axis square
set(gcf,'Color','w');
title('Output grid after interpolation')

end








    %float_out_array=zeros((out_col_end-out_col_start+1)*(out_row_end-out_row_start+1)*4096*2,1);
                    csv_file=[mrsi_path mrsi_file '.csv'];
                csv_file_fid=fopen(csv_file,'w');
                
    voxel_count=0;
    for col=out_col_start:out_col_end
        for row=out_row_start:out_row_end
            %voxel_index=(col-out_col_start)*(out_row_end-out_row_start+1)+1;
            float_out_array=zeros(4096*2,1);
            voxel_index=1;
            for kk=1:4096
                float_out_array((voxel_index-1)*4096*2+kk*2-1)=real(csi_3d_2x_fid(row,col,kk));
                float_out_array((voxel_index-1)*4096*2+kk*2)=imag(csi_3d_2x_fid(row,col,kk));
            end
            
                out_file=[mrsi_file '_' num2str(col) '_' num2str(row) '.out'];
                sdf_file=[mrsi_path mrsi_file '_' num2str(col) '_' num2str(row) '.out'];
                sdf_file_id=fopen(sdf_file,'wb');
                fwrite(sdf_file_id,float_out_array,'float');
                fclose(sdf_file_id);
                sample_rate=5000;
                n_col=1
                n_row=1
                frame_size=4096;
                slaser_lcmodel_process_mrsi_sdf(mrsi_path,out_file,sample_rate,frame_size,n_col,n_row);
            if(show_ps==1)
                command=['gv -orientation=seascape ' mrsi_path out_file '.PS &'];
            unix(command);
            end
        lcm_results=textread([mrsi_path out_file '.csv'],'%s','delimiter','\n');
        misc_starting_index=-1;
        misc_results=textread([mrsi_path out_file '.tab'],'%s','delimiter','\n')
        [misc_r misc_c]=size(misc_results);
        if misc_starting_index<0
        for misc_index=1:misc_r
            misc_content=char(misc_results(misc_index));
            if length(misc_content)>6
            if misc_content(1:6)=='$$MISC'
                break;
            end
            end
        end
        misc_starting_index=misc_index+1;
        end
        misc_starting_index;
		%lcm_results;
        misc1=char(misc_results(misc_starting_index+0))
        fwhm_start=7;
        for fwhm_index=fwhm_start:length(misc1)
            if misc1(fwhm_index)=='p'
                break;
            end
            if(fwhm_index==length(misc1))
                disp('something is wrong')
                asdf
            end
        end

        fwhm_end=fwhm_index-1;
        fwhm=str2num(misc1(fwhm_start:fwhm_end))
        snr_end=length(misc1);
        for snr_index=snr_end:-1:1
            %snr_index
            if misc1(snr_index)=='='
                break;
            end
            if(snr_index==1)
                disp('something is wrong')
                asfd
            end
        end
        snr_start=snr_index+1;
        snr=str2num(misc1(snr_start:snr_end));
        %adf
		lcm1=strtrim(char(lcm_results(1)));
		lcm2=strtrim(char(lcm_results(2)));
		lcm1=strtrim(lcm1(11:end));
		lcm2=strtrim(lcm2(11:end));
			
		if(voxel_count==0)
		        %fprintf(fid,'%s %s %s %s %s %s %s %s %s %s %s %s %s %s %s\n','pfile name',',','Date',',','Time',',','Real Time',',','Temp C',',','Suppressed Water Area',',','Unsuppressed Water Area',',',lcm1);
		        %fprintf(csv_file_fid,'%s %s %s %s %s\n','Col',',','Row',',',lcm1,',','misc1',',','misc2',',','misc3',',','misc4',',','misc5',',','misc6');
				fprintf(csv_file_fid,'%s %s %s %s %s %s %s %s %s\n','Col',',','Row',',',lcm1,',','FWHM (ppm)',',','SNR');

        end
                        %fprintf(fid,'%s %s %s %s %s %s %s %s %6.2f %s %20.2f %s %20.2f %s %s\n',pfile,',',date_str,',',time_str,',',time_real_str,',',temp,',',w_area_sup,',',w_area_unsup,',',lcm2);
                        %fprintf(csv_file_fid,'%d %s %d %s %s %s %s %s %s %s %s %s %s %s %s %s %s\n',col,',',row,',',lcm2,',',char(misc_results(misc_starting_index+0)),',',char(misc_results(misc_starting_index+1)),',',char(misc_results(misc_starting_index+2)),',',char(misc_results(misc_starting_index+3)),',',char(misc_results(misc_starting_index+4)),',',char(misc_results(misc_starting_index+5)));
                        fprintf(csv_file_fid,'%d %s %d %s %s %s %f %s %f\n',col,',',row,',',lcm2,',',fwhm,',',snr);

		voxel_count=voxel_count+1	
        end
    end
    fclose(csv_file_fid);
   