%% ======================================================================
%  CAT168 - Questão 5: Sensor virtual PMC para a posição da bola
%  Entradas: v1, v2 (tensões das células)   Saída: y (posição, pol.)
%  Arquivo de dados: ball_pt.xlsx (mesma pasta deste script)
%  Rodar no Octave:  >> q5_sensor_virtual
%  ======================================================================
1;  % (linha obrigatória no Octave: indica que o arquivo é um script com funções)

%% ---------------------- FUNÇÕES AUXILIARES ----------------------------
% A PMC tem 1 camada oculta (tanh) e saída linear.
% Todos os pesos ficam num único vetor "theta" para o otimizador.

function [W1,b1,W2,b2] = desempacota(theta, n, H)
  i = 0;
  W1 = reshape(theta(i+1:i+H*n), H, n); i = i + H*n;   % entrada -> oculta
  b1 = theta(i+1:i+H);                  i = i + H;     % bias ocultos
  W2 = reshape(theta(i+1:i+H), 1, H);   i = i + H;     % oculta -> saída
  b2 = theta(i+1);                                      % bias da saída
end

function yh = pmc_saida(theta, X, H)
  [W1,b1,W2,b2] = desempacota(theta, columns(X), H);
  A  = tanh(X*W1' + b1');          % camada oculta
  yh = A*W2' + b2;                 % saída linear
end

function [J, g] = pmc_custo(theta, X, y, H, alfa)
  % Custo = 0,5*EQM + regularização L2 (alfa) ; g = gradiente (backpropagation)
  N = rows(X);
  [W1,b1,W2,b2] = desempacota(theta, columns(X), H);
  A  = tanh(X*W1' + b1');
  e  = (A*W2' + b2) - y;
  J  = 0.5*mean(e.^2) + 0.5*alfa/N*(sum(W1(:).^2) + sum(W2.^2));
  d2  = e/N;                              % delta da saída
  gW2 = d2'*A + alfa/N*W2;   gb2 = sum(d2);
  d1  = (d2*W2).*(1 - A.^2);              % delta da camada oculta
  gW1 = d1'*X + alfa/N*W1;   gb1 = sum(d1,1)';
  g   = [gW1(:); gb1; gW2(:); gb2];
end

function theta = pmc_treina(X, y, H, alfa)
  % Inicialização aleatória (Glorot) + otimização quase-Newton (fminunc/BFGS)
  n = columns(X);
  s = sqrt(6/(n+H));
  theta0 = [ (2*rand(H*n,1)-1)*s; zeros(H,1); (2*rand(H,1)-1)*s; 0 ];
  opc = optimset('GradObj','on','MaxIter',3000,'TolFun',1e-12,'TolX',1e-12,'Display','off');
  theta = fminunc(@(t) pmc_custo(t, X, y, H, alfa), theta0, opc);
end

%% ---------------------- PASSO 1: LEITURA DOS DADOS --------------------
pkg load io                       % pacote para ler .xlsx
M = xlsread('ball_pt.xlsx');      % 3 linhas (v1, v2, y) x 67 colunas
X = M(1:2,:)';                    % 67x2  -> [v1 v2]
y = M(3,:)';                      % 67x1  -> posição (pol.)
N = rows(X);
printf('Amostras: %d | y de %.3f a %.3f pol.\n', N, min(y), max(y));

%% ---------------------- PASSO 2: SEPARAR O TESTE-CEGO -----------------
rand('state', 42);                % semente fixa -> resultados reproduzíveis
idx   = randperm(N);
nTest = round(0.2*N);             % 20% para teste-cego
iTest = idx(1:nTest);  iTr = idx(nTest+1:end);
Xtr = X(iTr,:);  ytr = y(iTr);    % treino + seleção da topologia
Xte = X(iTest,:); yte = y(iTest); % só é usado no final!

%% ---------------------- PASSO 3: NORMALIZAÇÃO (z-score) ---------------
% média e desvio calculados SÓ com o treino (o teste não pode "vazar")
mx = mean(Xtr); sx = std(Xtr);  my = mean(ytr); sy = std(ytr);
Ztr = (Xtr - mx)./sx;   ttr = (ytr - my)/sy;

%% ---------------------- PASSO 4: ESCOLHA DA TOPOLOGIA -----------------
% Validação cruzada 5-fold, repetida 5 vezes (nova partição e nova
% inicialização a cada repetição) -> 25 treinos por topologia.
Hs = 1:10;  K = 5;  R = 5;  alfa = 1e-4;
rmse_cv = zeros(numel(Hs), K*R);
for a = 1:numel(Hs)
  H = Hs(a);  c = 0;
  for r = 1:R
    rand('state', 100*r);
    p = randperm(rows(Ztr));
    dobras = mod(0:rows(Ztr)-1, K) + 1;          % rótulo da dobra
    for k = 1:K
      iv = p(dobras == k);  it = p(dobras ~= k);
      th = pmc_treina(Ztr(it,:), ttr(it), H, alfa);
      e  = (pmc_saida(th, Ztr(iv,:), H)*sy + my) - ytr(iv);   % erro em pol.
      c  = c + 1;  rmse_cv(a,c) = sqrt(mean(e.^2));
    end
  end
  printf('2-%d-1: RMSE CV = %.4f +- %.4f pol.\n', H, mean(rmse_cv(a,:)), std(rmse_cv(a,:)));
end
media = mean(rmse_cv,2);  desvio = std(rmse_cv,0,2);

% Regra de um desvio-padrão (parcimônia): menor rede cujo erro médio
% não passa do (melhor erro + desvio do melhor)
[~, ib]  = min(media);
limite   = media(ib) + desvio(ib);
iesc     = find(media <= limite, 1);
Hesc     = Hs(iesc);
printf('\nMenor erro: 2-%d-1 | limite = %.4f | ESCOLHIDA: 2-%d-1 (%d parâmetros)\n', ...
       Hs(ib), limite, Hesc, Hesc*2 + Hesc + Hesc + 1);

%% ---------------------- PASSO 5: TREINO FINAL E TESTE-CEGO ------------
% treina a rede escolhida com todo o treino (5 inicializações, fica a de
% menor erro de TREINO - o teste continua intocado)
melhorJ = Inf;
for r = 1:5
  rand('state', 1000 + r);
  th = pmc_treina(Ztr, ttr, Hesc, alfa);
  J  = pmc_custo(th, Ztr, ttr, Hesc, alfa);
  if J < melhorJ, melhorJ = J; theta = th; end
end
yte_est = pmc_saida(theta, (Xte - mx)./sx, Hesc)*sy + my;
e    = yte_est - yte;
RMSE = sqrt(mean(e.^2));  MAE = mean(abs(e));
R2   = 1 - sum(e.^2)/sum((yte - mean(yte)).^2);
printf('\nTESTE-CEGO (%d amostras): RMSE = %.4f pol. | MAE = %.4f pol. | R2 = %.4f\n', ...
       nTest, RMSE, MAE, R2);

%% ---------------------- PASSO 6: SALVAR TABELA E FIGURAS --------------
T = [Hs' media desvio];
fid = fopen('q5_selecao_topologia.csv','w');
fprintf(fid,'neuronios_ocultos;rmse_cv_medio;desvio\n');
fprintf(fid,'%d;%.4f;%.4f\n', T');
fclose(fid);

yall = pmc_saida(theta, (X - mx)./sx, Hesc)*sy + my;   % rede em toda a faixa
[ys, io] = sort(y);
figure('position',[100 100 1000 750]);
subplot(2,2,1);
errorbar(Hs, media, desvio, 'o-'); hold on;
plot([Hs(1) Hs(end)], [limite limite], 'r--');
plot(Hesc, media(iesc), 'rs', 'markersize', 12, 'linewidth', 2);
ylim([0 max(media+desvio)]); xlim([0 11]);
xlabel('Neurônios ocultos'); ylabel('RMSE CV (pol.)'); title('Seleção da topologia'); grid on;
subplot(2,2,2);
plot(yte, yte_est, 'o', 'markerfacecolor','b'); hold on;
plot([0 3], [0 3], 'k--');
xlabel('y real (pol.)'); ylabel('y estimado (pol.)');
title(sprintf('Teste-cego: RMSE = %.4f pol.', RMSE)); grid on;
subplot(2,2,3);
plot(ys, X(io,1), 'o-', ys, X(io,2), 's-');
xlabel('y (pol.)'); ylabel('Tensão (V)'); legend('v1','v2'); title('Tensões x posição'); grid on;
subplot(2,2,4);
stem(ys, yall(io) - ys);
xlabel('y (pol.)'); ylabel('Resíduo (pol.)'); title('Resíduo na faixa toda'); grid on;
print('-dpng', '-r120', 'q5_resultados.png');
disp('Arquivos gerados: q5_selecao_topologia.csv, q5_resultados.png');
