
function slaser_lcmodel_process_sdf(mrs_path,mrs_file,sample_rate,frame_size,col,row);
echo off
pfile=[mrs_path mrs_file]
fid=fopen(pfile,'r'); 

data=fread(fid,'float');
size(data)
fclose(fid);
indexr=1:2:length(data);
indexi=2:2:length(data);
data_r=data(indexr);
data_i=data(indexi);
data_c=data_r+i*data_i;
roi_fid=data_c;
if(length(roi_fid)/col/row==frame_size)
%asdf
%plot(abs(roi_fid));
%asdf
process_slaser_fid_mrsi_lcmodel(roi_fid,mrs_path,mrs_file,sample_rate,frame_size,col,row);
command=['~/.lcmodel/bin/lcmodel <' mrs_path mrs_file '.CONTROL']
unix(command);
else
    disp('something is wrong');
end



%command=['gv -orientation=seascape ' mrs_path mrs_file '.PS &'];
%unix(command);