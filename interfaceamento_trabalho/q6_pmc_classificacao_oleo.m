%% ======================================================================
%  CAT168 - Questão 6: PMC para classificar a pureza do óleo
%  Topologia 3-10-1, tanh nas duas camadas, backpropagation online
%  Arquivo de dados: dadosTrafos.xlsx (abas tab_treinamento e tab_teste)
%  Rodar no Octave:  >> q6_pmc_classificacao_oleo
%  ======================================================================
1;

%% ---------------------- FUNÇÕES AUXILIARES ----------------------------
function D = le_aba_texto(arquivo, aba)
  % Na planilha, cada linha está como TEXTO numa única célula e com
  % vírgula decimal ("-6,508e-01   1,097e-01 ..."). Aqui convertemos.
  [~, ~, raw] = xlsread(arquivo, aba);
  linhas = raw(2:end, 1);                       % pula o cabeçalho
  linhas = linhas(cellfun(@ischar, linhas));
  D = [];
  for i = 1:numel(linhas)
    D(i,:) = sscanf(strrep(linhas{i}, ',', '.'), '%f')';
  end
end

function [y, A] = propaga(x, W1, b1, W2, b2)
  A = tanh(W1*x + b1);          % camada oculta (10x1)
  y = tanh(W2*A + b2);          % saída (escalar entre -1 e +1)
end

function EM = eqm(X, d, W1, b1, W2, b2)
  % Erro Quadrático Médio: EM = 1/(2p) * soma (d - y)^2
  p = rows(X); s = 0;
  for k = 1:p
    s = s + (d(k) - propaga(X(k,:)', W1, b1, W2, b2))^2;
  end
  EM = s/(2*p);
end

%% ---------------------- PASSO 1: LEITURA DOS DADOS --------------------
pkg load io
Dtr = le_aba_texto('dadosTrafos.xlsx', 'tab_treinamento');   % 30 x 4
Xte = le_aba_texto('dadosTrafos.xlsx', 'tab_teste');         % 10 x 3
Xtr = Dtr(:,1:3);  dtr = Dtr(:,4);                           % d = -1 (C1) ou +1 (C2)
printf('Treino: %d amostras | Teste: %d amostras\n', rows(Xtr), rows(Xte));

%% ---------------------- PASSO 2: NORMALIZAÇÃO (z-score) ---------------
% x3 vai até ~12 e saturaria a tanh; usamos média/desvio do TREINO
mu = mean(Xtr);  sd = std(Xtr);
Ztr = (Xtr - mu)./sd;   Zte = (Xte - mu)./sd;

%% ---------------------- PASSO 3: PARÂMETROS DO TREINO -----------------
n = 3;  H = 10;            % entradas e neurônios ocultos
eta = 0.1;                 % taxa de aprendizado
epsilon = 1e-6;            % precisão do critério de parada
maxEpocas = 50000;         % limite de segurança
sementes = [1 2];          % um treino por semente (T1, T2). Para 5 treinos: [1 2 3 4 5]
nT = numel(sementes);

res = struct();
for t = 1:nT
  %% ---- PASSO 4: PESOS INICIAIS ALEATÓRIOS EM [0, 1] ----
  rand('state', sementes(t));
  W1 = rand(H, n);  b1 = rand(H, 1);  W2 = rand(1, H);  b2 = rand;
  res(t).W1_0 = W1; res(t).b1_0 = b1; res(t).W2_0 = W2; res(t).b2_0 = b2;

  %% ---- PASSO 5: BACKPROPAGATION ONLINE (amostra a amostra) ----
  EMant = eqm(Ztr, dtr, W1, b1, W2, b2);
  hist  = EMant;
  epoca = 0;
  while true
    epoca = epoca + 1;
    for k = 1:rows(Ztr)
      x = Ztr(k,:)';
      [y, A] = propaga(x, W1, b1, W2, b2);
      delta2 = (dtr(k) - y) * (1 - y^2);          % gradiente local da saída
      delta1 = (W2' * delta2) .* (1 - A.^2);      % gradientes locais ocultos
      W2 = W2 + eta * delta2 * A';   b2 = b2 + eta * delta2;
      W1 = W1 + eta * delta1 * x';   b1 = b1 + eta * delta1;
    end
    EMatual = eqm(Ztr, dtr, W1, b1, W2, b2);
    hist(end+1) = EMatual;
    % critério de parada: |EM(atual) - EM(anterior)| <= epsilon
    if abs(EMatual - EMant) <= epsilon || epoca >= maxEpocas, break; end
    EMant = EMatual;
  end

  % acerto no treino
  ytr = zeros(rows(Ztr),1);
  for k = 1:rows(Ztr), ytr(k) = propaga(Ztr(k,:)', W1, b1, W2, b2); end
  acerto = mean(sign(ytr) == dtr)*100;
  printf('T%d: %d épocas | EQM final = %.6f | acerto no treino = %.1f%%\n', ...
         t, epoca, EMatual, acerto);
  errados = find(sign(ytr) ~= dtr);
  for k = errados', printf('    amostra %d errada (d = %+d, y = %.3f)\n', k, dtr(k), ytr(k)); end

  res(t).W1 = W1; res(t).b1 = b1; res(t).W2 = W2; res(t).b2 = b2;
  res(t).epocas = epoca; res(t).EQM = EMatual; res(t).acerto = acerto; res(t).hist = hist;

  %% ---- PASSO 6: CLASSIFICAR AS AMOSTRAS NOVAS ----
  for k = 1:rows(Zte)
    res(t).yte(k,1) = propaga(Zte(k,:)', W1, b1, W2, b2);
  end
end

%% ---------------------- PASSO 7: MOSTRAR E SALVAR RESULTADOS ----------
for t = 1:nT
  printf('\n===== Pesos finais T%d =====  (b2 = %.4f)\n', t, res(t).b2);
  printf('  j    w1(j,1)   w1(j,2)   w1(j,3)    b1(j)    w2(1,j)\n');
  printf('%3d %9.4f %9.4f %9.4f %9.4f %9.4f\n', [(1:H)' res(t).W1 res(t).b1 res(t).W2']');
end

printf('\n===== Classificação das amostras de teste =====\n');
fid = fopen('q6_classificacao_teste.csv','w');
fprintf(fid, 'amostra;x1;x2;x3');
for t = 1:nT, fprintf(fid, ';saida_T%d;y_T%d', t, t); end
fprintf(fid, ';classe\n');
for k = 1:rows(Xte)
  printf('%2d | x = [%7.4f %7.4f %7.4f] |', k, Xte(k,:));
  fprintf(fid, '%d;%.4f;%.4f;%.4f', k, Xte(k,:));
  for t = 1:nT
    s = res(t).yte(k);
    printf(' T%d: %+d (%.3f)', t, sign(s), s);
    fprintf(fid, ';%.4f;%+d', s, sign(s));
  end
  classe = 'C1'; if sign(res(1).yte(k)) > 0, classe = 'C2'; end
  printf(' -> %s\n', classe);
  fprintf(fid, ';%s\n', classe);
end
fclose(fid);

% pesos iniciais e finais (para a tabela do relatório)
fid = fopen('q6_pesos.csv','w');
fprintf(fid, 'treino;fase;j;w1_j1;w1_j2;w1_j3;b1_j;w2_1j\n');
for t = 1:nT
  fases = {'inicial','final'};
  P = {[res(t).W1_0 res(t).b1_0 res(t).W2_0'], [res(t).W1 res(t).b1 res(t).W2']};
  B = [res(t).b2_0 res(t).b2];
  for f = 1:2
    for j = 1:H, fprintf(fid, 'T%d;%s;%d;%.4f;%.4f;%.4f;%.4f;%.4f\n', t, fases{f}, j, P{f}(j,:)); end
    fprintf(fid, 'T%d;%s;b2;;;;%.4f;\n', t, fases{f}, B(f));
  end
end
fclose(fid);

figure;
cores = lines(nT);
for t = 1:nT
  semilogy(0:numel(res(t).hist)-1, res(t).hist, 'color', cores(t,:), 'linewidth', 1.5); hold on;
end
xlabel('Época'); ylabel('EQM'); grid on;
legend(arrayfun(@(t) sprintf('T%d (%d épocas)', t, res(t).epocas), 1:nT, 'UniformOutput', false));
title('Evolução do EQM durante o treinamento');
print('-dpng', '-r120', 'q6_eqm.png');
disp('Arquivos gerados: q6_pesos.csv, q6_classificacao_teste.csv, q6_eqm.png');
