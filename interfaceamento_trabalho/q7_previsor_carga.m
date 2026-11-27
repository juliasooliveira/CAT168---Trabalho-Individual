%% ======================================================================
%  CAT168 - Questão 7: Previsor neural RECURSIVO de carga (1 a 24 h)
%  Entradas mínimas: PA(k-1), PA(k-2), PA(k-24)
%  Arquivo de dados: carga_eletrica.xlsx
%  Rodar no Octave:  >> q7_previsor_carga      (leva alguns minutos)
%  ======================================================================
1;

%% ---------------------- FUNÇÕES AUXILIARES (PMC) ----------------------
function [W1,b1,W2,b2] = desempacota(theta, n, H)
  i = 0;
  W1 = reshape(theta(i+1:i+H*n), H, n); i = i + H*n;
  b1 = theta(i+1:i+H);                  i = i + H;
  W2 = reshape(theta(i+1:i+H), 1, H);   i = i + H;
  b2 = theta(i+1);
end

function yh = pmc_saida(theta, X, H)
  [W1,b1,W2,b2] = desempacota(theta, columns(X), H);
  yh = tanh(X*W1' + b1')*W2' + b2;
end

function [J, g] = pmc_custo(theta, X, y, H, alfa)
  N = rows(X);
  [W1,b1,W2,b2] = desempacota(theta, columns(X), H);
  A  = tanh(X*W1' + b1');
  e  = (A*W2' + b2) - y;
  J  = 0.5*mean(e.^2) + 0.5*alfa/N*(sum(W1(:).^2) + sum(W2.^2));
  d2  = e/N;
  gW2 = d2'*A + alfa/N*W2;   gb2 = sum(d2);
  d1  = (d2*W2).*(1 - A.^2);
  gW1 = d1'*X + alfa/N*W1;   gb1 = sum(d1,1)';
  g   = [gW1(:); gb1; gW2(:); gb2];
end

function theta = pmc_treina(X, y, H, alfa)
  n = columns(X);  s = sqrt(6/(n+H));
  theta0 = [ (2*rand(H*n,1)-1)*s; zeros(H,1); (2*rand(H,1)-1)*s; 0 ];
  opc = optimset('GradObj','on','MaxIter',2000,'TolFun',1e-10,'TolX',1e-10,'Display','off');
  theta = fminunc(@(t) pmc_custo(t, X, y, H, alfa), theta0, opc);
end

%% ---------------------- FUNÇÕES AUXILIARES (SÉRIE) --------------------
function X = monta_entradas(serie, t, atrasos, usa_hora)
  % monta a linha de entrada para prever a hora t (vetor de índices t)
  X = zeros(numel(t), numel(atrasos) + 2*usa_hora);
  for j = 1:numel(atrasos)
    X(:,j) = serie(t - atrasos(j));
  end
  if usa_hora
    hora = mod(t(:) - 1, 24);                 % supõe 1a amostra = 0 h
    X(:,end-1) = sin(2*pi*hora/24);
    X(:,end)   = cos(2*pi*hora/24);
  end
end

function Yp = previsao_recursiva(theta, H, s, origens, atrasos, usa_hora, hz)
  % Para cada origem k: prevê k+1, ..., k+hz.  Cada previsão é colocada
  % na série e passa a ser usada como PA(k-1), PA(k-2)... no passo seguinte.
  % Atrasos que caem no passado (ex.: k-24, k-168) continuam sendo medições.
  Yp = zeros(numel(origens), hz);
  for i = 1:numel(origens)
    k  = origens(i);
    sb = s;                               % cópia da série (normalizada)
    sb(k+1:end) = NaN;                    % "esconde" o futuro
    for h = 1:hz
      t = k + h;
      sb(t) = pmc_saida(theta, monta_entradas(sb, t, atrasos, usa_hora), H);
      Yp(i,h) = sb(t);
    end
  end
end

%% ---------------------- PASSO 1: LEITURA DOS DADOS --------------------
pkg load io
P = xlsread('carga_eletrica.xlsx');  P = P(:);
N = numel(P);
printf('%d horas (%.0f dias) | %g a %g MW | média %.0f MW\n', N, N/24, min(P), max(P), mean(P));

%% ---------------------- PASSO 2: DIVISÃO CRONOLÓGICA ------------------
% SEM embaralhar: o passado treina, o futuro testa
nTr = round(0.70*N);  nVa = round(0.15*N);
fimTr = nTr;  fimVa = nTr + nVa;          % treino 1..fimTr | val. ..fimVa | teste ..N
printf('Treino: 1-%d | Validação: %d-%d | Teste-cego: %d-%d\n', fimTr, fimTr+1, fimVa, fimVa+1, N);

%% ---------------------- PASSO 3: NORMALIZAÇÃO [0, 1] ------------------
% mínimo e máximo do TREINO (não usa informação do futuro)
Pmin = min(P(1:fimTr));  Pmax = max(P(1:fimTr));
s = (P - Pmin)/(Pmax - Pmin);
desnorm = @(z) z*(Pmax - Pmin) + Pmin;

%% ---------------------- PASSO 4: CANDIDATOS ---------------------------
cand(1).nome = 'A'; cand(1).atrasos = [1 2 24];     cand(1).hora = 0;
cand(2).nome = 'B'; cand(2).atrasos = [1 2 24 168]; cand(2).hora = 0;
cand(3).nome = 'C'; cand(3).atrasos = [1 2 24 168]; cand(3).hora = 1;
Hs = [3 5 10 20];  nSem = 5;  alfa = 1e-3;  hz = 24;
lagMax = 168;                               % mesmo início p/ todos (comparação justa)

tTr = (lagMax+1):fimTr;                     % horas-alvo do treino
origVa = fimTr:(fimVa - hz);                % origens da validação (janela móvel)
origTe = fimVa:(N - hz);                    % origens do teste-cego
alvo = @(orig) P(orig(:) + (1:hz));         % valores reais (MW), uma linha por origem

mape = @(real, prev) 100*mean(abs(prev(:) - real(:))./real(:));
rmse = @(real, prev) sqrt(mean((prev(:) - real(:)).^2));

%% ---------------------- PASSO 5: TREINO E SELEÇÃO ---------------------
tab = [];  modelos = {};
for c = 1:numel(cand)
  Xtr = monta_entradas(s, tTr, cand(c).atrasos, cand(c).hora);  ytr = s(tTr);
  for H = Hs
    melhor = Inf;
    for sem = 1:nSem                        % 5 inicializações; fica a melhor na VALIDAÇÃO
      rand('state', sem);
      th = pmc_treina(Xtr, ytr, H, alfa);
      Yv = desnorm(previsao_recursiva(th, H, s, origVa, cand(c).atrasos, cand(c).hora, hz));
      m  = mape(alvo(origVa), Yv);
      if m < melhor, melhor = m; thBest = th; YvBest = Yv; end
    end
    Yt = desnorm(previsao_recursiva(thBest, H, s, origTe, cand(c).atrasos, cand(c).hora, hz));
    tab(end+1,:) = [c H melhor rmse(alvo(origVa), YvBest) mape(alvo(origTe), Yt) rmse(alvo(origTe), Yt)];
    modelos{end+1} = struct('theta', thBest, 'c', c, 'H', H, 'Yt', Yt);
    printf('%s, %2d ocultos | val: MAPE %5.2f%%  RMSE %6.1f MW | teste: MAPE %5.2f%%  RMSE %6.1f MW\n', ...
           cand(c).nome, H, tab(end,3:6));
  end
end

% escolha pelo MAPE recursivo da VALIDAÇÃO (o teste só documenta)
[~, ie] = min(tab(:,3));
esc = modelos{ie};
printf('\nESCOLHIDO: candidato %s com %d neurônios ocultos\n', cand(esc.c).nome, esc.H);

%% ---------------------- PASSO 6: TESTE-CEGO E PERSISTÊNCIA ------------
Rte = alvo(origTe);
Yt  = esc.Yt;
Ypers = P(origTe(:) + (1:hz) - 24);        % persistência: repete o dia anterior
printf('Teste-cego (%d previsões de 24 h): PMC  MAPE = %.2f%%  RMSE = %.1f MW\n', ...
       numel(origTe), mape(Rte, Yt), rmse(Rte, Yt));
printf('                                   Pers. MAPE = %.2f%%  RMSE = %.1f MW\n', ...
       mape(Rte, Ypers), rmse(Rte, Ypers));

mape_h  = 100*mean(abs(Yt - Rte)./Rte);    % MAPE por horizonte (1 a 24)
mapeP_h = 100*mean(abs(Ypers - Rte)./Rte);
rmse_h  = sqrt(mean((Yt - Rte).^2));
rmseP_h = sqrt(mean((Ypers - Rte).^2));

%% ---------------------- PASSO 7: SALVAR TABELAS E FIGURA --------------
fid = fopen('q7_selecao_candidatos.csv','w');
fprintf(fid, 'entradas;ocultos;mape_val;rmse_val;mape_teste;rmse_teste\n');
for i = 1:rows(tab)
  fprintf(fid, '%s;%d;%.2f;%.1f;%.2f;%.1f\n', cand(tab(i,1)).nome, tab(i,2:6));
end
fclose(fid);

fid = fopen('q7_metricas_por_horizonte.csv','w');
fprintf(fid, 'h;mape_pmc;rmse_pmc;mape_persistencia;rmse_persistencia\n');
fprintf(fid, '%d;%.2f;%.1f;%.2f;%.1f\n', [(1:hz)' mape_h' rmse_h' mapeP_h' rmseP_h']');
fclose(fid);

fid = fopen('q7_teste_cego.csv','w');
fprintf(fid, 'origem;h;real_MW;pmc_MW;persistencia_MW\n');
for i = 1:numel(origTe)
  for h = 1:hz
    fprintf(fid, '%d;%d;%.1f;%.1f;%.1f\n', origTe(i), h, Rte(i,h), Yt(i,h), Ypers(i,h));
  end
end
fclose(fid);

figure('position', [100 100 1100 420]);
subplot(1,2,1);
plot(1:hz, mape_h, 'o-', 1:hz, mapeP_h, 's--');
xlabel('Horizonte h (horas)'); ylabel('MAPE (%)'); grid on;
legend('PMC recursiva', 'Persistência'); title('MAPE por horizonte (teste-cego)');
subplot(1,2,2);
meia_noite = origTe(mod(origTe, 24) == 0);      % origem às 23 h -> previsão começa 0 h
plot(fimVa+1:N, P(fimVa+1:N), 'k', 'linewidth', 1.2); hold on;
for k = meia_noite
  i = find(origTe == k);
  plot(k+1:k+hz, Yt(i,:), 'r', 'linewidth', 1.2);
end
xlabel('Hora da série'); ylabel('PA (MW)'); grid on;
legend('Medido', 'Previsão de 24 h (PMC)'); title('Previsões iniciadas à 0 h');
print('-dpng', '-r120', 'q7_resultados.png');
disp('Arquivos gerados: q7_selecao_candidatos.csv, q7_metricas_por_horizonte.csv, q7_teste_cego.csv, q7_resultados.png');
