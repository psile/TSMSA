function run_IPI(img)
    opt.dw = 50;
    opt.dh = 50;
    opt.x_step = 10;
    opt.y_step = 10;

    I = double(img);

    % Apply winRPCA_median function
    [A, E] = winRPCA_median(I, opt);


end