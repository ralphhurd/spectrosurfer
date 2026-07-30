clear
close all


if(1)
mrs_path='/home/lcmuser/P75264.7/';
mrs_file='P75264.7.out';
end

if(0)
mrs_path='/';
mrs_file='';
end

sample_rate=5000;
col=2;
row=1;
frame_size=4096;
slaser_lcmodel_process_mrsi_sdf(mrs_path,mrs_file,sample_rate,frame_size,col,row);



