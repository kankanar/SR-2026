load('/home/rs/15IT91R04/Kankana/project_nmf/Yale_ex_B_504_32_sample01.mat');
capW = cell(1);
for i=1:4%numel(X)
Z = [];
Z = [Z,double(X{i})./255];
W = rand(2016,size(Z,1));
W = normcols(W);
P = zeros(2016,size(Z,2));
M2 = zeros(2016,size(Z,2));
M1 = zeros(2016,2016);
A =zeros(2016,2016);
mu = 0.001;
err = Inf;
lambda = 0.01;
ita = 0.00001;
for j=1:30
   
        dJ = 4*(W'*W) - W*(A+A') + W*(M1+M1')/mu - (A+A')*W + (M1+M1')*W/mu + (2*W*Z - 2*P +2*M2/mu)*Z';
        %dJ = dJ./max(max(dJ));
        W = W - ita*dJ;
        W = normcols(W);
   
    A = (2*Z*Z'+ mu*W'*W + M1)*inv(2*Z*Z'+mu*eye(size(Z*Z')));
    P = (mu*W*Z + M2)*inv(2*lambda+mu*eye(size(M2,2)));
    M1 = M1+mu*(W'*W - A);
    M2 = M2 + mu*(W*Z - P);
    mu = min(1.2*mu,10^5);
    err=norm((W'*W)*Z-Z,'fro')/norm(Z,'fro')
    
end
im = X{3}(:,4)./255;
imshow(reshape((W'*W*im*255),[48,42]),[])
%save('learnedProjectionMatrix','W');
capW(i) ={ W};
end

nX = cell(1);
nXM = cell(1);
nY = cell(1);
for i=1:4%numel(X)
    x = [];
    for j=1:size(X{1,i},2)
        im = X{1,i}(:,j)./255;
%         recerror = [];
%         for k=1:numel(capW)
%           feat = capW{k}*im;  
%           rec = (capW{k})'*feat;
%           rec = rec;
%           recerror(k) = sqrt(immse(im, rec));
%         end
%         [~,idx] = min(recerror)
        feat = capW{i}*im;
        x = [x,feat];  
    end
    nX{i} = x;
    nXM{i} = mean(x,2);
end
for i=1:4%numel(Y)
    y = [];
    for j=1:size(Y{1,i},2)
        im = Y{1,i}(:,j)/255;
%         recerror = [];
%         for k=1:numel(capW)
%           feat = capW{k}*im;  
%           recerror(k) = sqrt(immse(nXM{i}, feat));
%         end
%        [~,idx] = min(recerror)
        feat = capW{i}*im;
        y = [y,feat];  
    end
    nY{i} = y;
end
save('Yale_ex_B_2016_32_sample01_feature','nX','nY');