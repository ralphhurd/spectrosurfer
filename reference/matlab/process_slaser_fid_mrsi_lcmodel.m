function process_slaser_fid_lcmodel(fid,path,roi_name,sample_rate,frame_size,col,row)
%temp=37;
pfile=roi_name;
total_size=length(fid);
%pfile=['ROI' num2str(roi_num)];
%path_pfile=[path '/' pfile];

%[csi_3d_lcmodel csi_3d]=recon_presscsi_lcmodel(path_pfile);
%raw_file=[path '/' pfile '.RAW'];
raw_file=[path pfile '.RAW'];
%raw_file=[path '/' num2str(roi_num) '.RAW'];


%control_file=[path '/' pfile '.CONTROL'];
control_file=[path pfile '.CONTROL'];

%control_file=[path '/' num2str(roi_num) '.CONTROL'];
fid_raw_file=fopen(raw_file,'wb');
fid_control_file=fopen(control_file,'wb');

fprintf(fid_control_file,' $LCMODL\n');
fprintf(fid_control_file,' KEY= 210387309\n');
fprintf(fid_control_file,' TITLE=''');
fprintf(fid_control_file, pfile);
%vox_size=vox_num*2*2.25;
%vox_size=20;

%fprintf(fid_control_file, ' VOI=');
%fprintf(fid_control_file, num2str(vox_size));
%fprintf(fid_control_file, 'ml Calib= 1.00''\n');
fprintf(fid_control_file, ' Calib= 1.00''\n');

%fprintf(fid_control_file, ' HZPPPM=     127.73787\n');
fprintf(fid_control_file, ' HZPPPM=     127.765093\n');
fprintf(fid_control_file, ' PPMST=     4.3000\n');
%fprintf(fid_control_file, ' PPMST=     4.0000\n');

fprintf(fid_control_file, ' PPMEND=    0.1000\n');
if(sample_rate==5000)
fprintf(fid_control_file, ' DELTAT= 0.000200000\n');
end
if(sample_rate==2500)
fprintf(fid_control_file, ' DELTAT= 0.000400000\n');
end

fprintf(fid_control_file, [' NUNFIL=        ' num2str(frame_size) '\n']);
%fprintf(fid_control_file, [' NUNFIL= 4096\n']);

%fprintf(fid_control_file, ' ECCDON=.FALSE.\n');
%fprintf(fid_control_file, ' PPMSHF=0.0\n');

%fprintf(fid_control_file, ' PPMREF(1,2)=3.2\n');
%fprintf(fid_control_file, ' DOREFS(1)=F\n');
%fprintf(fid_control_file, ' DOREFS(1)=F\n');
%fprintf(fid_control_file, ' DOREFS(2)=F\n');

%fprintf(fid_control_file, 'FIXSHF=T\n');


fprintf(fid_control_file, ' ECCDON=.TRUE.\n');

fprintf(fid_control_file, ' sddegz=     3.0\n');
fprintf(fid_control_file, ' sddegp=     3.0\n');

%fprintf(fid_control_file, ' CHSIMU(9) = ''MM12 @ 1.21 +- .01 FWHM=.15 < .2 +- .02 AMP=2. \n');
%fprintf(fid_control_file, '      @ 3.67 FWHM=.28 AMP=4. \n');
%fprintf(fid_control_file, '      @ 3.80 FWHM=.10 AMP=.8 \n');
%fprintf(fid_control_file, '      @ 4.10 FWHM=.35 AMP=8.''\n');


%fprintf(fid_control_file, ' CHSIMU(1) = ''Lip13a @ 0.28 +- .01 FWHM= .15 < .2 +- .035 AMP= 2.'' \n');
%fprintf(fid_control_file, ' CHSIMU(2) = ''Lip13b @ 0.28 +- .01 FWHM= .089 < .09 +- .035 AMP= 2.'' \n');
%fprintf(fid_control_file, ' CHSIMU(3) = ''Lip13c @ 0.30 +- .01 FWHM= .089 < .09 +- .035 AMP= 2.'' \n');
%fprintf(fid_control_file, ' CHSIMU(4) = ''Lip13d @ 0.26 +- .01 FWHM= .089 < .09 +- .035 AMP= 2.'' \n');
%CHSIMU(1) = 'Lip13a @ 1.28 +- .01 FWHM= .15 < .2 +- .035 AMP= 0.'
%CHSIMU(2) = 'Lip13b @ 1.28 +- .01 FWHM= .089 < .09 +- .035 AMP= 0.'
%CHSIMU(3) = 'Lip13c @ 1.30 +- .01 FWHM= .089 < .09 +- .035 AMP= 0.'
%CHSIMU(4) = 'Lip13d @ 1.26 +- .01 FWHM= .089 < .09 +- .035 AMP= 0.' 



%fprintf(fid_control_file, ' sddegz=     3.0\n');
%fprintf(fid_control_file, ' sddegp=     3.0\n');

%fprintf(fid_control_file, ' sddegz=     999.0\n');
%fprintf(fid_control_file, ' sddegp=     999.0\n');
%fprintf(fid_control_file, ' chomit=''Glyc'', ''Cit''\n');
%fprintf(fid_control_file, ' nomit=      2\n');
%fprintf(fid_control_file, ' NCOMBI= 2\n');
%fprintf(fid_control_file, ' CHCOMB(2)=''Glu+Gln''\n');
%fprintf(fid_control_file, ' NDCOLS= 16\n');
%fprintf(fid_control_file, ' NDROWS= 16\n');


if(1)
%fprintf(fid_control_file, ' NNORAT=1\n');
%fprintf(fid_control_file, ' NORATO(1)=Glc\n');


fprintf(fid_control_file, ' NSIMUL = 15\n');

%fprintf(fid_control_file, ' CHSIMU(15) = ''MM39 @ 3.88 +- .02 FWHM= .14 < .17 +- .015 AMP= 3.'' \n');
%fprintf(fid_control_file, ' CHSIMU(16) = ''MM30 @ 3.00 +- .02 FWHM= .14 < .17 +- .015 AMP= 3.'' \n');
fprintf(fid_control_file, ' CHSIMU(15) = ''MM30 @ 3.00 +- .02 FWHM= .14 < .17 +- .015 AMP= 3.'' \n');
%fprintf(fid_control_file, ' CHRATO(14) = ''MM39/MM09= 0.5 +- 0.55'' \n');
%fprintf(fid_control_file, ' CHRATO(15) = ''MM30/MM09= 0.5 +- 0.55'' \n');
fprintf(fid_control_file, ' CHRATO(14) = ''MM30/MM09= 0.5 +- 0.55'' \n');



fprintf(fid_control_file, ' DKNTMN=     0.02\n');
if(1)
fprintf(fid_control_file, ' NSDSH=     2\n');
fprintf(fid_control_file, ' CHSDSH(1)=''Cre''\n');
fprintf(fid_control_file, ' ALSDSH(1)=   0.001\n');
fprintf(fid_control_file, ' CHSDSH(2)=''PCr''\n');
fprintf(fid_control_file, ' ALSDSH(2)=   0.001\n');
end
end
fprintf(fid_control_file, ' NEACH= 99\n');

fprintf(fid_control_file, [' NDCOLS= ' num2str(col) '\n']);
fprintf(fid_control_file, [' NDROWS= ' num2str(row) '\n']);


fprintf(fid_control_file, ' ICOLST= 1\n');
%fprintf(fid_control_file, ' ICOLEN= 16\n');
fprintf(fid_control_file, [' ICOLEN= ' num2str(col) '\n']);
fprintf(fid_control_file, ' IROWST= 1\n');
%fprintf(fid_control_file, ' IROWEN= 16\n');
fprintf(fid_control_file, [' IROWEN= ' num2str(row) '\n']);
%fprintf(fid_control_file, ' FILBAS=''/home/lcmuser/.lcmodel/basis-sets/gamma_press_te35_128mhz_724d.basis''\n');

%fprintf(fid_control_file, ' FILBAS=''/home/lcmuser/.lcmodel/basis-sets/gamma_basis_TE35_B0_30_TE1_18_BW5000_N4096.basis''\n');
%fprintf(fid_control_file, ' FILBAS=''/home/lcmuser/.lcmodel/basis-sets/gamma_basis_TE35_B0_30_TE1_18_BW5000_N4096_gsh_phantom_5_7_18.basis''\n');
%fprintf(fid_control_file, ' FILBAS=''/home/lcmuser/.lcmodel/basis-sets/gamma_basis_TE35_B0_30_TE1_18_BW5000_N4096_gsh_phantom_7_19_18.basis''\n');
%fprintf(fid_control_file, ' FILBAS=''/home/lcmuser/.lcmodel/basis-sets/gamma_basis_TE35_B0_30_TE1_18_BW5000_N4096_gsh_naa_phantom_8_31_18.basis''\n');
%fprintf(fid_control_file, ' FILBAS=''/home/lcmuser/.lcmodel/basis-sets/gamma_basis_TE35_B0_30_TE1_18_BW5000_N4096_gsh_naa_asc_phantom_9_21_18.basis''\n');
%fprintf(fid_control_file, ' FILBAS=''/home/lcmuser/.lcmodel/basis-sets/gamma_basis_TE35_B0_30_TE1_18_BW5000_N4096_PCr_gsh_naa_asc_phantom_11_5_18.basis''\n');
%fprintf(fid_control_file, ' FILBAS=''/home/lcmuser/.lcmodel/basis-sets/gamma_basis_TE35_B0_30_TE1_18_BW5000_N4096_PCr_gsh_naa_asc_phantom_no_2HG_11_5_18.basis''\n');
%fprintf(fid_control_file, ' FILBAS=''/home/lcmuser/.lcmodel/basis-sets/slaser_30ms_37c.basis''\n');
%fprintf(fid_control_file, ' FILBAS=''/home/lcmuser/.lcmodel/basis-sets/slaser_30ms_37c_no_dha.basis''\n');
%fprintf(fid_control_file, ' FILBAS=''/home/lcmuser/.lcmodel/basis-sets/slaser_30ms_37c_no_dha_with_mac.basis''\n');
%fprintf(fid_control_file, ' FILBAS=''/home/lcmuser/.lcmodel/basis-sets/slaser_30ms_37c_no_dha_with_2mm.basis''\n');
%fprintf(fid_control_file, ' FILBAS=''/home/lcmuser/.lcmodel/basis-sets/slaser_30ms_37c_no_dha_with_all_mm.basis''\n');
%fprintf(fid_control_file, ' FILBAS=''/home/lcmuser/.lcmodel/basis-sets/slaser_35ms_37c_no_dha_with_2mm.basis''\n');
%fprintf(fid_control_file, ' FILBAS=''/home/lcmuser/.lcmodel/basis-sets/slaser_35ms_37c_no_dss_with_no_mm.basis''\n');
fprintf(fid_control_file, ' FILBAS=''/home/lcmuser/.lcmodel/basis-sets/slaser_30ms_37c_no_mm_pol_Oct_22.basis''\n');

%fprintf(fid_control_file, ' FILBAS=''/home/lcmuser/.lcmodel/basis-sets/slaser_30ms_37c_no_dss_with_no_mm_sim_cre_pcr_pol.basis''\n');
if(0)
if(temp>=34.5)
%fprintf(fid_control_file, ' FILBAS=''/home/lcmuser/.lcmodel/basis-sets/slaser_30ms_37c_no_dss_with_no_mm.basis''\n');
%fprintf(fid_control_file, ' FILBAS=''/home/lcmuser/.lcmodel/basis-sets/slaser_30ms_37c_no_dss_with_no_mm_sim_cre_pcr.basis''\n');
fprintf(fid_control_file, ' FILBAS=''/home/lcmuser/.lcmodel/basis-sets/slaser_30ms_37c_no_dss_with_no_mm_sim_cre_pcr_pol.basis''\n');
elseif(temp<34.5&&temp>=30)
%fprintf(fid_control_file, ' FILBAS=''/home/lcmuser/.lcmodel/basis-sets/slaser_30ms_20c_no_dss_with_no_mm.basis''\n');
%fprintf(fid_control_file, ' FILBAS=''/home/lcmuser/.lcmodel/basis-sets/slaser_30ms_28c_no_dss_with_no_mm_sim_cre_pcr.basis''\n');
fprintf(fid_control_file, ' FILBAS=''/home/lcmuser/.lcmodel/basis-sets/slaser_30ms_32c_no_dss_with_no_mm_sim_cre_pcr_pol.basis''\n');
elseif(temp<30&&temp>=26.5)

fprintf(fid_control_file, ' FILBAS=''/home/lcmuser/.lcmodel/basis-sets/slaser_30ms_28c_no_dss_with_no_mm_sim_cre_pcr_pol.basis''\n');
elseif(temp<26.5&&temp>=22.5)

fprintf(fid_control_file, ' FILBAS=''/home/lcmuser/.lcmodel/basis-sets/slaser_30ms_25c_no_dss_with_no_mm_sim_cre_pcr_pol.basis''\n');
elseif(temp<22.5&&temp>=17.5)

fprintf(fid_control_file, ' FILBAS=''/home/lcmuser/.lcmodel/basis-sets/slaser_30ms_20c_no_dss_with_no_mm_sim_cre_pcr_pol.basis''\n');
elseif(temp<17.5)

fprintf(fid_control_file, ' FILBAS=''/home/lcmuser/.lcmodel/basis-sets/slaser_30ms_15c_no_dss_with_no_mm_sim_cre_pcr_pol.basis''\n');
else
;
end
end
%fprintf(fid_control_file, ' FILBAS=''/home/lcmuser/.lcmodel/basis-sets/slaser_tea_168ms_j0_37c_no_dss_with_no_mm.basis''\n');
%fprintf(fid_control_file, ' FILBAS=''/home/lcmuser/.lcmodel/basis-sets/slaser_35ms_20c_no_dss_with_no_mm.basis''\n');
%fprintf(fid_control_file, ' FILBAS=''/home/lcmuser/.lcmodel/basis-sets/slaser_30ms_20c_no_dss_with_no_mm.basis''\n');





%fprintf(fid_control_file, ' FILBAS=''/home/lcmuser/.lcmodel/basis-sets/sead3T_30ms_03Nov2016.BASIS''\n');

%fprintf(fid_control_file, ' FILBAS=''/home/lcmuser/.lcmodel/basis-sets/gamma_basis_TE35_B0_30_TE1_18_BW5000_N4096_PCr_gsh_gssg_naa_asc_phantom_12_17_18.basis''\n');
%fprintf(fid_control_file, ' FILBAS=''/home/lcmuser/.lcmodel/basis-sets/gamma_basis_TE35_B0_30_TE1_18_BW5000_N4096_PCr_gsh_gssg_asc_phantom_02_01_19.basis''\n');


%fprintf(fid_control_file, ' FILBAS=''/home/lcmuser/.lcmodel/basis-sets/gamma_basis_TE35_B0_30_TE1_18_BW5000_N4096_gsh_phantom.basis''\n');


%fprintf(fid_control_file, ' FILRAW=''./');


fprintf(fid_control_file, ' FILRAW=''');
fprintf(fid_control_file, path);
fprintf(fid_control_file, pfile);
fprintf(fid_control_file, '.RAW''\n');


%fprintf(fid_control_file, ' FILPS=''./');

fprintf(fid_control_file, ' FILPS=''');
fprintf(fid_control_file, path);
fprintf(fid_control_file, pfile);
fprintf(fid_control_file, '.PS''\n');
%fprintf(fid_control_file, ' FILTAB=''./');
fprintf(fid_control_file, ' FILTAB=''');
fprintf(fid_control_file, path);
fprintf(fid_control_file, pfile);
fprintf(fid_control_file, '.tab''\n');
if(1)
%fprintf(fid_control_file, ' FILCSV=''./');
fprintf(fid_control_file, ' FILCSV=''');
fprintf(fid_control_file, path);
fprintf(fid_control_file, pfile);
fprintf(fid_control_file, '.csv''\n');
end

fprintf(fid_control_file, ' LTABLE=7\n');
fprintf(fid_control_file, ' LCSV=11\n');

fprintf(fid_control_file, ' $END\n');

fprintf(fid_raw_file,' $NMID\n');
fprintf(fid_raw_file,' ID=''');
fprintf(fid_raw_file, pfile);
%fprintf(fid_raw_file, 'ROI');
%fprintf(fid_raw_file, num2str(roi_num));
fprintf(fid_raw_file,'''\n');
fprintf(fid_raw_file,' FMTDAT=''(2E30.5)''\n');
fprintf(fid_raw_file,' VOLUME=     4.500000\n');
fprintf(fid_raw_file,' TRAMP=            1\n');
fprintf(fid_raw_file, ' $END\n');

fclose(fid_control_file);



            for f=1:total_size
                fprintf(fid_raw_file, '    %20.5f         %20.5f\n', real(fid(f)), imag(fid(f)));
            end

fclose(fid_raw_file);



    
    
  
