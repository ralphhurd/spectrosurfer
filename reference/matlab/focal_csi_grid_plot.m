clear
close all
grid_x_length=100;
grid_y_length=100;
grid_x_size=16;
grid_y_size=16;

figure
for(grid_x_index=2:grid_x_size)
        
    plot(repmat((grid_x_index-1)*grid_x_length+0,(grid_y_size*grid_y_length)),1:grid_y_size*grid_y_length,'k');
    hold on

end


    for(grid_y_index=2:grid_y_size)
    plot(1:grid_x_size*grid_x_length,repmat((grid_y_index-1)*grid_y_length+0,grid_x_length*grid_x_size),'k');
    hold on

    end


asdf
gaba_all=[gaba_all sum(real(all_g0_all_diff(gaba_range,i)))];
gaba_all_max=[gaba_all_max max(real(all_g0_all_diff(gaba_range,i)))];

plot(freq_index,real(all_g0_all_diff(:,13-i))+2.5e8*(i-1)-0*min(real(g0_all_diff(590:610))),'k','LineWidth',2);
txt=num2str(13-i);
text(5.5,2.5e8*(i-1)+1e8,txt,'FontSize',14)
if(i==12)
    txt='GABA';
    text(3.3,2.5e8*(i-1)+1.5e8,txt,'FontSize',14)
end