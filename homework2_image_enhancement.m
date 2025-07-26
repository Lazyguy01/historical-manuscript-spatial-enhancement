%% Homework 2 - Image Processing (Chapter 4)
%  Enhancement of Old Historical Images Using Spatial Filters
%  Image: 42679104.jpeg (Old Historical Manuscript)
clc; clear; close all;
pkg load image;

% Setup output directory
save_dir = 'output';
if ~exist(save_dir, 'dir'), mkdir(save_dir); end

% Octave compatibility shim for imgaussfilt
if ~exist('imgaussfilt','builtin') && ~exist('imgaussfilt','file')
  function out = imgaussfilt(im,s)
    n = 2*ceil(2*s)+1;
    out = imfilter(im, fspecial('gaussian',[n n],s), 'replicate');
  end
end

%% TASK 1
fprintf('--- Task 1: Original Image ---\n');
src = imread('42679104.jpeg');
if ndims(src) == 3
    gimg = rgb2gray(src);
else
    gimg = src;
end
[rows, cols] = size(gimg);
fprintf('Size: %d x %d | Type: %s\n', rows, cols, class(gimg));

fig1 = figure('Name','Task 1','NumberTitle','off','Position',[100 100 900 400]);
subplot(1,2,1); imshow(src);  title('Original (Color)','FontSize',12);
subplot(1,2,2); imshow(gimg); title('Grayscale Conversion','FontSize',12);
print(fig1, fullfile(save_dir,'task1_original.png'),'-dpng','-r150');

%% TASK 2
fprintf('\n--- Task 2: Smoothing Filters ---\n');

avg3  = imfilter(gimg, fspecial('average',[3 3]), 'symmetric');
avg5  = imfilter(gimg, fspecial('average',[5 5]), 'symmetric');
med3  = medfilt2(gimg, [3 3]);
med5  = medfilt2(gimg, [5 5]);
gau1  = imgaussfilt(gimg, 1.0);
gau2  = imgaussfilt(gimg, 2.0);
gau4  = imgaussfilt(gimg, 4.0);

fig2 = figure('Name','Task 2','NumberTitle','off','Position',[100 100 1200 600]);
subplot(2,4,1); imshow(gimg); title('Original','FontSize',11);
subplot(2,4,2); imshow(avg3); title('Avg 3x3','FontSize',11);
subplot(2,4,3); imshow(avg5); title('Avg 5x5','FontSize',11);
subplot(2,4,4); imshow(med3); title('Median 3x3','FontSize',11);
subplot(2,4,5); imshow(med5); title('Median 5x5','FontSize',11);
subplot(2,4,6); imshow(gau1); title('Gauss s=1.0','FontSize',11);
subplot(2,4,7); imshow(gau2); title('Gauss s=2.0','FontSize',11);
subplot(2,4,8); imshow(gau4); title('Gauss s=4.0','FontSize',11);
print(fig2, fullfile(save_dir,'task2_smoothing.png'),'-dpng','-r150');

fprintf('PSNR Avg 3x3  : %.2f dB\n', psnr(avg3, gimg));
fprintf('PSNR Avg 5x5  : %.2f dB\n', psnr(avg5, gimg));
fprintf('PSNR Med 3x3  : %.2f dB\n', psnr(med3, gimg));
fprintf('PSNR Med 5x5  : %.2f dB\n', psnr(med5, gimg));
fprintf('PSNR Gau s=1.0: %.2f dB\n', psnr(gau1, gimg));
fprintf('PSNR Gau s=2.0: %.2f dB\n', psnr(gau2, gimg));
fprintf('PSNR Gau s=4.0: %.2f dB\n', psnr(gau4, gimg));

%% TASK 3
fprintf('\n--- Task 3: Edge Detection ---\n');

dimg = im2double(gimg);
e_rob  = edge(gimg, 'roberts');
e_prew = edge(gimg, 'prewitt');
e_sob  = edge(gimg, 'sobel');

lap_k  = fspecial('laplacian', 0);
e_lap  = mat2gray(abs(imfilter(dimg, lap_k, 'replicate')));

log_k  = fspecial('log', [13 13], 2.5);
e_log  = edge(gimg, 'log');

fig3 = figure('Name','Task 3','NumberTitle','off','Position',[100 100 1100 700]);
subplot(2,3,1); imshow(gimg);  title('Original','FontSize',11);
subplot(2,3,2); imshow(e_rob); title('Roberts','FontSize',11);
subplot(2,3,3); imshow(e_prew);title('Prewitt','FontSize',11);
subplot(2,3,4); imshow(e_sob); title('Sobel','FontSize',11);
subplot(2,3,5); imshow(e_lap); title('Laplacian','FontSize',11);
subplot(2,3,6); imshow(e_log); title('LoG','FontSize',11);
print(fig3, fullfile(save_dir,'task3_edges.png'),'-dpng','-r150');

%% TASK 4
fprintf('\n--- Task 4: Edge Enhancement ---\n');

lap_kern = [0 1 0; 1 -4 1; 0 1 0];
lap_resp = imfilter(dimg, lap_kern, 'replicate');
sharp_lap = im2uint8(mat2gray(dimg - lap_resp));

blur_img = imgaussfilt(dimg, 2.5);
mask_img = dimg - blur_img;
kk = 1.8;
sharp_hb = im2uint8(mat2gray(dimg + kk * mask_img));

fig4 = figure('Name','Task 4','NumberTitle','off','Position',[100 100 1100 700]);
subplot(2,3,1); imshow(gimg);         title('Original','FontSize',11);
subplot(2,3,2); imshow(lap_resp,[]); title('Laplacian Response','FontSize',11);
subplot(2,3,3); imshow(sharp_lap);    title('Laplacian Sharpened','FontSize',11);
subplot(2,3,4); imshow(im2uint8(blur_img*255)); title('Blurred','FontSize',11);
subplot(2,3,5); imshow(mask_img,[]);  title('Detail Mask','FontSize',11);
subplot(2,3,6); imshow(sharp_hb);     title('High-Boost (k=1.8)','FontSize',11);
print(fig4, fullfile(save_dir,'task4_enhancement.png'),'-dpng','-r150');

%% TASK 5
fprintf('\n--- Task 5: Kernel Analysis ---\n');

fprintf('\nMean 3x3 Kernel:\n'); disp(fspecial('average',[3 3]));
fprintf('Gaussian Kernel (s=2.0, 7x7):\n'); disp(fspecial('gaussian',[7 7],2.0));
fprintf('Laplacian Kernel:\n'); disp(lap_kern);
fprintf('LoG Kernel (13x13, s=2.5):\n'); disp(log_k);

fprintf('Roberts:  Gx=[1 0;0 -1]  Gy=[0 1;-1 0]\n');
fprintf('Prewitt Gx:\n'); disp([-1 0 1;-1 0 1;-1 0 1]);
fprintf('Sobel Gx:\n');   disp([-1 0 1;-2 0 2;-1 0 1]);

fig5a = figure('Name','Task 5a','NumberTitle','off','Position',[100 100 1100 700]);
for ii = 1:5
    sz = [3 5 7 11 15];
    flt = imfilter(gimg, fspecial('average',[sz(ii) sz(ii)]), 'replicate');
    subplot(2,3,ii); imshow(flt); title(sprintf('Avg %dx%d',sz(ii),sz(ii)),'FontSize',11);
end
subplot(2,3,6); imshow(gimg); title('Original','FontSize',11);
print(fig5a, fullfile(save_dir,'task5_size.png'),'-dpng','-r150');

fig5b = figure('Name','Task 5b','NumberTitle','off','Position',[100 100 1100 700]);
sigs = [0.5 1.0 2.0 3.0 5.0];
for ii = 1:5
    flt = imgaussfilt(gimg, sigs(ii));
    subplot(2,3,ii); imshow(flt); title(sprintf('Gauss s=%.1f',sigs(ii)),'FontSize',11);
end
subplot(2,3,6); imshow(gimg); title('Original','FontSize',11);
print(fig5b, fullfile(save_dir,'task5_sigma.png'),'-dpng','-r150');

fprintf('\nBoundary: replicate used throughout.\n');
fprintf('\n=== Done ===\n');
