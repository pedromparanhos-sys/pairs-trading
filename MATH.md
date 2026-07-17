# Apêndice Matemático — Pairs Trading com Kalman Filter

Este documento deriva a teoria por trás das escolhas técnicas do projeto. Cada seção conecta a formulação matemática aos resultados empíricos observados com o par QQQ/XLK.

---

## 1. Cointegração e Estacionariedade do Spread

### Definição formal

Uma série temporal $X_t$ é integrada de ordem 1, denotada $X_t \sim I(1)$, se sua primeira diferença $\Delta X_t = X_t - X_{t-1}$ é estacionária ($I(0)$), mas o nível $X_t$ em si não é. Preços de ativos financeiros tipicamente seguem esse comportamento — eles têm raiz unitária.

Duas séries $I(1)$, $P_A(t)$ e $P_B(t)$, são **cointegradas** se existe um escalar $\beta$ tal que a combinação linear

$$\text{spread}_t = P_A(t) - \beta \cdot P_B(t) \sim I(0)$$

isto é, o spread é estacionário mesmo que cada série individualmente não seja. A intuição econômica é que as duas séries compartilham uma tendência estocástica comum — desvios do equilíbrio de longo prazo são temporários.

### Teste de Engle-Granger passo a passo

**Passo 1 — Regressão OLS para estimar $\beta$:**

$$P_A(t) = \alpha + \beta \cdot P_B(t) + \varepsilon_t$$

O estimador OLS $\hat{\beta}$ é superconsistente quando as séries são cointegradas — converge para o valor verdadeiro a uma taxa $T$ em vez de $\sqrt{T}$.

**Passo 2 — Teste ADF nos resíduos:**

Os resíduos da regressão são $\hat{\varepsilon}_t = P_A(t) - \hat{\alpha} - \hat{\beta} \cdot P_B(t)$. Aplica-se o teste Augmented Dickey-Fuller sob a hipótese nula de raiz unitária:

$$\Delta \hat{\varepsilon}_t = \rho \hat{\varepsilon}_{t-1} + \sum_{j=1}^{p} \gamma_j \Delta \hat{\varepsilon}_{t-j} + u_t$$

Rejeitar $H_0: \rho = 0$ (raiz unitária) equivale a concluir que $\hat{\varepsilon}_t$ é estacionário.

**Passo 3 — Por que isso é equivalente a testar cointegração:**

Se $\hat{\varepsilon}_t \sim I(0)$, então por definição $P_A(t) - \hat{\beta} P_B(t) \sim I(0)$, e as séries são cointegradas com vetor de cointegração $[1, -\hat{\beta}]$. O p-value do ADF nos resíduos mede a probabilidade de observar a estatística de teste se a hipótese nula de não-cointegração fosse verdadeira.

**Observação sobre as distribuições críticas:** os valores críticos para o teste nos resíduos diferem dos valores críticos do ADF padrão (Engle-Granger tabula distribuições específicas para resíduos de regressão), o que `statsmodels.tsa.stattools.coint` trata internamente.

### Teste de Johansen — generalização multivariada

O teste de Johansen formula o problema como um modelo VAR(k):

$$\Delta \mathbf{X}_t = \Pi \mathbf{X}_{t-1} + \sum_{i=1}^{k-1} \Gamma_i \Delta \mathbf{X}_{t-i} + \varepsilon_t$$

onde $\mathbf{X}_t = [P_A(t), P_B(t)]'$. A matriz $\Pi = \alpha \beta'$ tem posto $r$ igual ao número de vetores de cointegração. O teste de traço testa $H_0: \text{rank}(\Pi) \leq r$ via:

$$\lambda_{\text{trace}}(r) = -T \sum_{i=r+1}^{n} \ln(1 - \hat{\lambda}_i)$$

onde $\hat{\lambda}_i$ são os autovalores estimados. Vantagens sobre Engle-Granger: (1) não pressupõe qual variável é dependente, eliminando viés de endogeneidade; (2) detecta múltiplos vetores de cointegração; (3) tem maior poder estatístico em amostras finitas.

### Conexão com os resultados do projeto

No histórico completo de 2018–2026 (≈2.100 pregões), **nenhum par passou simultaneamente** em Engle-Granger ($p < 0.05$) e Johansen ao nível de 95%. Isso é consistente com cointegração instável no tempo — o vetor de cointegração $\beta$ varia entre janelas de 2 anos de 3.8 a 4.5 para QQQ/XLK, tornando a hipótese de $\beta$ constante (implícita no OLS de janela completa) incorreta. Em janelas rolantes de 504 dias, QQQ/XLK foi selecionado em 6 de 15 janelas — evidência de que a cointegração existe, mas é estruturalmente não-estacionária.

---

## 2. Half-life via Processo de Ornstein-Uhlenbeck

### Equação diferencial estocástica

O processo de Ornstein-Uhlenbeck (OU) é o modelo contínuo canônico para reversão à média:

$$dX_t = \theta(\mu - X_t)\,dt + \sigma\,dW_t$$

onde $\theta > 0$ é a velocidade de reversão, $\mu$ é a média de longo prazo, $\sigma$ é a volatilidade instantânea e $W_t$ é um movimento Browniano padrão. A solução exata é:

$$X_t = \mu + (X_0 - \mu)\,e^{-\theta t} + \sigma \int_0^t e^{-\theta(t-s)}\,dW_s$$

### Discretização para dados diários

Para $\Delta t = 1$ (pregão diário), o processo OU discretiza como:

$$X_t - X_{t-1} = \theta \mu \cdot \Delta t - \theta \cdot X_{t-1} \cdot \Delta t + \varepsilon_t$$

Reagrupando com $\alpha = \theta\mu\,\Delta t$ e $\beta = -\theta\,\Delta t$:

$$\Delta X_t = \alpha + \beta \cdot X_{t-1} + \varepsilon_t, \quad \varepsilon_t \sim \mathcal{N}(0, \sigma^2)$$

Esta é exatamente a regressão implementada em `_half_life()` em [selection/cointegration.py](selection/cointegration.py):

```python
model = sm.OLS(df["delta_spread"], sm.add_constant(df["spread_lag"])).fit()
coef = model.params["spread_lag"]  # = β = -θ·Δt
```

### Derivação do half-life

O valor esperado do desvio em relação à média, partindo de $X_0 - \mu$, decai exponencialmente:

$$\mathbb{E}[X_t - \mu \mid X_0] = (X_0 - \mu)\,e^{-\theta t}$$

O **half-life** $\tau_{1/2}$ é o tempo para o desvio esperado cair à metade:

$$\frac{1}{2} = e^{-\theta\,\tau_{1/2}}$$

$$\tau_{1/2} = \frac{\ln 2}{\theta}$$

Como $\hat{\beta} = -\hat{\theta}\,\Delta t$ (com $\Delta t = 1$ dia), temos $\hat{\theta} = -\hat{\beta}$, e portanto:

$$\boxed{\tau_{1/2} = -\frac{\ln 2}{\hat{\beta}}}$$

Note que $\hat{\beta} < 0$ é necessário para reversão à média (coeficiente negativo no lag = força restauradora). Se $\hat{\beta} \geq 0$, o spread é explosivo ou random walk, e `_half_life()` retorna $+\infty$.

### Conexão com os resultados do projeto

Para QQQ/XLK nas janelas rolantes de 2 anos, o half-life estimado variou entre **11 e 17 dias** — consistente com um processo de reversão moderada. O half-life observado de ≈13 dias implica $\hat{\theta} \approx \ln(2)/13 \approx 0.053$ por dia, ou seja, o spread reverte ≈5.3% do desvio a cada pregão. Na prática, o holding médio observado foi de 1.65 dias, muito abaixo dos 13 dias teóricos — evidência de que o ruído diário do spread ($\sigma_{\text{diário}} \approx 0.42$) supera o sinal de reversão na escala de um único dia.

---

## 3. Kalman Filter para Hedge Ratio Dinâmico

### Modelo de espaço de estados

O Kalman Filter modela o problema como um sistema linear com estado latente. No projeto, o **estado** é o vetor $\mathbf{x}_t = [\beta_t, \alpha_t]'$ (hedge ratio e intercepto), e a **observação** é o preço de QQQ.

**Equação de observação** (como $P_A(t)$ é observado dado o estado):

$$y_t = \mathbf{F}_t \mathbf{x}_t + v_t, \quad v_t \sim \mathcal{N}(0, R)$$

onde $y_t = P_A(t)$, $\mathbf{F}_t = [P_B(t),\; 1]$ (vetor-linha variável no tempo — por isso a matriz de observação é fornecida diretamente ao `pykalman`, não estimada via EM).

**Equação de estado** (como o hedge ratio evolui no tempo):

$$\mathbf{x}_t = \mathbf{x}_{t-1} + \mathbf{w}_t, \quad \mathbf{w}_t \sim \mathcal{N}(\mathbf{0}, Q)$$

Esta é uma random walk — o hedge ratio pode derivar suavemente. $Q$ e $R$ são estimados via EM.

### Equações de predição

Dado o estado estimado $\hat{\mathbf{x}}_{t-1|t-1}$ e a covariância $P_{t-1|t-1}$ ao final do passo $t-1$:

$$\hat{\mathbf{x}}_{t|t-1} = \hat{\mathbf{x}}_{t-1|t-1}$$

$$P_{t|t-1} = P_{t-1|t-1} + Q$$

A covariância cresce a cada passo (incerteza aumenta na ausência de nova observação).

### Equações de atualização

Ao receber a nova observação $y_t$:

**Inovação** (erro de predição):

$$\tilde{y}_t = y_t - \mathbf{F}_t \hat{\mathbf{x}}_{t|t-1}$$

**Covariância da inovação:**

$$S_t = \mathbf{F}_t P_{t|t-1} \mathbf{F}_t^\top + R$$

**Ganho de Kalman:**

$$\mathbf{K}_t = P_{t|t-1} \mathbf{F}_t^\top S_t^{-1}$$

**Atualização do estado:**

$$\hat{\mathbf{x}}_{t|t} = \hat{\mathbf{x}}_{t|t-1} + \mathbf{K}_t \tilde{y}_t$$

**Atualização da covariância:**

$$P_{t|t} = (I - \mathbf{K}_t \mathbf{F}_t)\,P_{t|t-1}$$

### Intuição do ganho de Kalman

$\mathbf{K}_t$ pondera quanto da inovação $\tilde{y}_t$ incorporar ao estado. Nos extremos:

- Se $R \to 0$ (observações muito confiáveis): $S_t \approx \mathbf{F}_t P_{t|t-1} \mathbf{F}_t^\top$, $\mathbf{K}_t \to \mathbf{F}_t^{-\top}$, e o estado é corrigido agressivamente a cada observação.
- Se $Q \to 0$ (estado muito estável): $P_{t|t-1} \approx P_{0}$ constante e pequeno, $\mathbf{K}_t \to 0$, e novas observações têm pouco efeito — o hedge ratio quase não varia.

No projeto, $Q$ e $R$ estimados via EM encontram o equilíbrio: o hedge ratio se adapta suavemente sem sobreajustar ao ruído diário.

### Estimação de Q e R via EM

O algoritmo Expectation-Maximization alterna entre:

- **E-step:** dado $Q$ e $R$ atuais, roda o filtro de Kalman + smoother para obter $\mathbb{E}[\mathbf{x}_t]$ e $\mathbb{E}[\mathbf{x}_t \mathbf{x}_t^\top]$ para todo $t$.
- **M-step:** atualiza $Q$ e $R$ maximizando a log-verossimilhança esperada em forma fechada.

`pykalman` implementa isso com `n_iter=10` iterações (parâmetro `EM_N_ITER` em [kalman/filter.py](kalman/filter.py)).

### Walk-forward sem look-ahead

No walk-forward ([backtest/walk_forward.py](backtest/walk_forward.py)), o filtro é treinado na janela de treino (504 dias) e continuado no período de teste via `filter_update` — aplicando as equações de predição e atualização tick a tick, sem reestimar $Q$ e $R$. O z-score do período de teste é normalizado com $\mu$ e $\sigma$ do spread de treino, garantindo que nenhuma informação futura vaze para os sinais.

### Conexão com os resultados do projeto

O spread via OLS estático apresentou ADF p-value = **0.6306** (não estacionário). O spread via Kalman dinâmico, com $\beta_t$ variando de ≈3.8 a ≈4.5 ao longo de 8 anos, apresentou ADF p-value = **0.0111** — estacionário ao nível de 1%. O Kalman torna a cointegração detectável ao remover a não-estacionariedade do hedge ratio.

---

## 4. Z-score como Normalização para Geração de Sinais

### Distribuição do spread sob equilíbrio

Sob a hipótese de que o spread $S_t$ segue um processo estacionário com média $\mu_t$ e desvio padrão $\sigma_t$ (ambos estimados em uma janela móvel de 30 dias para capturar variação lenta), o **z-score** é:

$$z_t = \frac{S_t - \hat{\mu}_t}{\hat{\sigma}_t}$$

Pelo teorema central do limite aplicado a processos estacionários com memória curta (condição de mixing satisfeita para processos OU com $\theta > 0$), $z_t$ é aproximadamente distribuído como:

$$z_t \approx \mathcal{N}(0, 1) \quad \text{quando o spread está em equilíbrio}$$

### Justificativa dos thresholds

Sob $z_t \sim \mathcal{N}(0,1)$:

| Threshold | $P(\|z\| > k)$ | Interpretação |
|---|---|---|
| $k = 1.0$ | 31.7% | Muito frequente, muitos falsos sinais |
| $k = 2.0$ | **4.6%** | Evento raro — spread em cauda, reversão provável |
| $k = 2.5$ | 1.2% | Mais conservador, menos trades |
| $k = 3.5$ | **0.047%** | Evento extremo — stop loss |

O threshold de **entrada em ±2σ** corresponde a rejeitar $H_0$ (spread em equilíbrio) ao nível de 5% bilateral. O threshold de **stop loss em ±3.5σ** corresponde à cauda extrema (0.05%) — sinal de que o spread está divergindo estruturalmente, não apenas com ruído.

### Janela móvel de 30 dias

A estimativa com janela móvel $w$:

$$\hat{\mu}_t = \frac{1}{w}\sum_{i=0}^{w-1} S_{t-i}, \qquad \hat{\sigma}_t = \sqrt{\frac{1}{w-1}\sum_{i=0}^{w-1}(S_{t-i} - \hat{\mu}_t)^2}$$

A janela de **30 dias** foi escolhida na análise de sensibilidade como o melhor equilíbrio entre:
- **Janela curta (20d):** $\hat{\mu}_t$ e $\hat{\sigma}_t$ reagem rápido, mas com alta variância — z-scores instáveis.
- **Janela longa (60d):** estimativas estáveis, mas lentas para capturar mudanças de regime no spread.

### Máquina de estados tick a tick

A implementação em [signals/zscore.py](signals/zscore.py) processa o z-score em loop explícito (não vetorizado) para garantir causalidade estrita: a decisão em $t$ depende apenas de $z_1, \ldots, z_t$, nunca de $z_{t+1}, \ldots, z_T$. A vetorização introduziria look-ahead bias via `pandas.shift` aplicado retroativamente.

### Conexão com os resultados do projeto

Com `entry=2.0`, `exit=0.5`, `stop=3.5` e janela de 30 dias: 84 sinais de entrada gerados, 74 trades fechados, win rate de 70.3%. O Sharpe in-sample de 1.01 e o Sharpe médio out-of-sample de 0.79 (12 janelas) sugerem que a normalização captura genuinamente desvios de equilíbrio — embora o holding médio de 1.65 dias indique que o ruído diário cruza a banda de saída (±0.5σ) antes que a reversão completa se desenvolva.

---

## Referências

- Engle, R. F., & Granger, C. W. J. (1987). "Co-integration and error correction: Representation, estimation, and testing." *Econometrica*, 55(2), 251–276.
- Johansen, S. (1988). "Statistical analysis of cointegration vectors." *Journal of Economic Dynamics and Control*, 12(2–3), 231–254.
- Uhlenbeck, G. E., & Ornstein, L. S. (1930). "On the theory of the Brownian motion." *Physical Review*, 36(5), 823–841.
- Kalman, R. E. (1960). "A new approach to linear filtering and prediction problems." *Journal of Basic Engineering*, 82(1), 35–45.
- Hamilton, J. D. (1994). *Time Series Analysis*. Princeton University Press. (Capítulos 19–20: cointegração e modelos de espaço de estados.)
