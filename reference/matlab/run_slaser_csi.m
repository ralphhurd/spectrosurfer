clear
close all


if(0)

mrsi_path='/home/lcmuser/P91136.7/';
mrsi_file='P91136.7';
matrix_size=16;

end

if(0)

mrsi_path='/home/lcmuser/donna_data/';
mrsi_file='testcsi50_cortical';
matrix_size=16;
%out_col_start=9;
%out_col_end=23;
%out_row_start=11;
%out_row_end=21;
end
if(0)

mrsi_path='/home/lcmuser/donna_data/';
mrsi_file='testcsi50_r_subcort';
matrix_size=14;
out_col_start=14;
out_col_end=15;
out_row_start=15;
out_row_end=16;
end

if(1)

mrsi_path='/home/lcmuser/piglet_3t2_11_21_25/';
mrsi_file='P66560.7';
matrix_size=8;
out_col_start=1;
out_col_end=32;
out_row_start=1;
out_row_end=32;
end
if(0)

mrsi_path='/home/lcmuser/P40448.7/';
mrsi_file='P40448.7';
matrix_size=16;

end

if(0)

mrsi_path='/home/lcmuser/P75264.7/';
mrsi_file='P75264.7';
matrix_size=16;

%out_col_start=1;
%out_col_end=32;
%out_row_start=1;
%out_row_end=32;

end

if(0)

mrsi_path='/home/lcmuser/P15872.7/';
mrsi_file='P15872.7';
matrix_size=14;


end

if(0)

mrsi_path='/home/lcmuser/P75264.7/';
mrsi_file='P75264.7';
matrix_size=16;

end




if(exist('out_col_start')&&exist('out_col_end')&&exist('out_row_start')&&exist('out_row_end'))
    if(out_col_start>=1&&out_col_start<=out_col_end&&out_col_end<=32&&out_row_start>=1&&out_row_start<=out_row_end&&out_row_end<=32)
        
          %recon_slaser_csi_lcmodel_individual_new_plot(mrsi_path, mrsi_file, matrix_size,out_col_start,out_col_end,out_row_start,out_row_end)
          %recon_slaser_csi_lcmodel_individual_new_plot_normalized(mrsi_path, mrsi_file, matrix_size,out_col_start,out_col_end,out_row_start,out_row_end)
          %recon_slaser_csi_lcmodel_snr_fwhm(mrsi_path, mrsi_file, matrix_size,out_col_start,out_col_end,out_row_start,out_row_end)
          recon_slaser_csi_lcmodel_snr_fwhm_piglet_siam(mrsi_path, mrsi_file, matrix_size,out_col_start,out_col_end,out_row_start,out_row_end)

    else
        disp('something is wrong')
        asdf
    end
else
  
    %recon_slaser_csi_lcmodel_individual_new_plot(mrsi_path, mrsi_file,matrix_size)
     %recon_slaser_csi_lcmodel_individual_new_plot_normalized(mrsi_path, mrsi_file, matrix_size,out_col_start,out_col_end,out_row_start,out_row_end)
     %recon_slaser_csi_lcmodel_snr_fwhm(mrsi_path, mrsi_file, matrix_size,out_col_start,out_col_end,out_row_start,out_row_end)
     recon_slaser_csi_lcmodel_snr_fwhm_piglet_siam(mrsi_path, mrsi_file, matrix_size,out_col_start,out_col_end,out_row_start,out_row_end)

end

