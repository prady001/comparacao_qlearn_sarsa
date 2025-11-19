[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/dc7UwOEG)

# Comparação entre Q-Learning e SARSA

Este projeto compara dois algoritmos fundamentais de Aprendizado por Reforço: **Q-Learning** e **SARSA**, testando-os em dois ambientes clássicos: **Taxi-v3** e **CliffWalking-v1**.

## Índice

- [Como Executar](#como-executar)
- [Comparação no Ambiente Taxi-Driver](#1-comparação-no-ambiente-taxi-driver)
- [Comparação no Ambiente Cliff Walking](#2-comparação-no-ambiente-cliff-walking)
- [Diferenças Gerais entre Q-Learning e SARSA](#3-diferenças-gerais-entre-q-learning-e-sarsa)
- [Tabela Comparativa](#tabela-comparativa)
- [Conclusão](#conclusão)

## Como Executar

### Pré-requisitos

```bash
# Instalar dependências
pip install -r requirements.txt
```

### Treinamento no Taxi-Driver

```bash
python TaxiDriver.py
```

Este script irá:
- Treinar ambos os algoritmos (Q-Learning e SARSA)
- Gerar gráficos comparativos na pasta `results/`
- Salvar as Q-tables treinadas

### Treinamento no Cliff Walking

```bash
cd cliff_walking
python main.py
```

Este script irá:
- Treinar ambos os algoritmos com diferentes configurações de epsilon
- Gerar gráficos na pasta `plots/`
- Executar episódios de demonstração com renderização visual

## 1. Comparação no Ambiente Taxi-Driver

### Resultados no ambiente Taxi-v3

Após treinar ambos os algoritmos com os mesmos parâmetros base (`alpha=0.1`, `gamma=0.99`, `epsilon=0.1`, `episodes=5000`), realizamos experimentos variando cada hiperparâmetro individualmente para entender seu impacto no desempenho.

O **Q-Learning** apresentou uma convergência mais rápida nas primeiras centenas de episódios, enquanto o **SARSA** demonstrou maior estabilidade ao longo do treinamento. No final, ambos os algoritmos alcançaram desempenho similar.

### Análise de Hiperparâmetros

#### Impacto da Taxa de Aprendizado (Alpha)

![Comparação Alpha](results/comparacao_alpha.jpg)

**Observações:**
- **Alpha = 0.01**: Convergência muito lenta para ambos os algoritmos, requerendo mais episódios para aprender
- **Alpha = 0.1**: Melhor equilíbrio entre velocidade de aprendizado e estabilidade
- **Alpha = 0.9**: Causa instabilidade significativa, com oscilações frequentes nas recompensas

#### Impacto da Taxa de Exploração (Epsilon)

![Comparação Epsilon](results/comparacao_epsilon.jpg)

**Observações:**
- **Epsilon = 0.1**: Menos exploração, convergência mais rápida, mas com risco de convergir para ótimos locais
- **Epsilon = 0.5 e 0.9**: Maior exploração do espaço de estados, especialmente benéfico no início do treinamento
- Q-Learning mostrou-se mais robusto a diferentes valores de epsilon

#### Impacto do Fator de Desconto (Gamma)

![Comparação Gamma](results/comparacao_gamma.jpg)

**Observações:**
- **Gamma próximo a 1.0** (ex: 0.99): Valoriza recompensas de longo prazo, resultando em políticas mais estratégicas
- **Gamma menor** (ex: 0.5): Foco em recompensas imediatas, convergência mais rápida mas políticas sub-ótimas
- No ambiente Taxi, `gamma=0.99` geralmente resulta nas melhores políticas

### Análise Detalhada dos Resultados

**Características observadas:**

- **Q-Learning**:
  - Convergência mais rápida no início (primeiras 1000 iterações)
  - Maior variância nos resultados durante o treinamento
  - Aprende a política ótima independente da exploração

- **SARSA**:
  - Curva de aprendizado mais estável com menos oscilações
  - Início mais lento em comparação ao Q-Learning
  - Comportamento mais previsível e robusto

- **Comportamento Final**:
  - Ambos os agentes atingiram políticas ótimas ou quase ótimas
  - Completam o objetivo de pegar e entregar o passageiro com o mínimo de passos
  - A validação com 100 episódios mostrou recompensas médias próximas do ótimo
  - Q-Learning apresentou uma pequena vantagem em termos de recompensa total

## 2. Comparação no Ambiente Cliff Walking

### Resultados no CliffWalking-v1

No ambiente **Cliff Walking**, existe um dilema interessante: há um **caminho seguro** (mais longo, distante do precipício) e um **caminho perigoso** (mais curto, próximo ao precipício). Este cenário revelou diferenças comportamentais significativas entre os algoritmos.

### Treinamento com Política Epsilon-Greedy (ε=0.1)

![Comparação Cliff Walking](cliff_walking/plots/cliff_eps01_rolling50.png)

**Observações com epsilon-greedy:**

- **Q-Learning**:
  - Mostra maior variabilidade na recompensa ao longo do treinamento
  - Quedas mais frequentes no precipício durante a exploração
  - Média de recompensa menor devido às penalidades por quedas
  
- **SARSA**:
  - Mantém uma curva mais estável e consistente
  - Aprende a evitar o precipício mesmo durante a exploração
  - Eventualmente alcança uma recompensa média mais alta

### Comportamento com Política Greedy Pura (ε=0.0)

![Comparação Cliff Walking Greedy](cliff_walking/plots/cliff_greedy_rolling50.png)

**Diferenças cruciais observadas:**

- **Q-Learning**:
  - Continua a tomar o caminho mais curto, próximo ao precipício
  - Busca o caminho matematicamente ótimo (menor número de passos)
  - Comportamento "otimista" e arriscado
  
- **SARSA**:
  - Segue um caminho mais seguro, distante do precipício
  - Prefere uma rota um pouco mais longa, mas com menor risco
  - Comportamento "conservador" e robusto

### Gráficos Adicionais Gerados

O treinamento também gera gráficos individuais detalhados para cada algoritmo:

**Q-Learning:**
- `cliff_walking/plots/qlearning_rewards.jpg` - Recompensas brutas por episódio
- `cliff_walking/plots/qlearning_actions.jpg` - Número de ações por episódio
- `cliff_walking/plots/qlearning_smoothed.jpg` - Recompensas suavizadas (janela=100)

**SARSA:**
- `cliff_walking/plots/sarsa_rewards.jpg` - Recompensas brutas por episódio
- `cliff_walking/plots/sarsa_actions.jpg` - Número de ações por episódio
- `cliff_walking/plots/sarsa_smoothed.jpg` - Recompensas suavizadas (janela=100)

**Gráfico de recompensas brutas (epsilon=0.1):**
- `cliff_walking/plots/cliff_raw_rewards_eps01.png` - Comparação direta sem suavização

### Análise Profunda dos Resultados

**Por que essa diferença ocorre?**

A diferença fundamental está na equação de atualização:

- **Q-Learning** atualiza considerando a **melhor ação possível** no próximo estado (max Q), assumindo comportamento ótimo (sem exploração)
- **SARSA** atualiza considerando a **ação que realmente será tomada** no próximo estado, incluindo possíveis explorações

**Implicações práticas:**

1. **Q-Learning**: Escolhe o caminho que seria ótimo em um mundo perfeito (sem erros de exploração), mas que na prática é arriscado durante o treinamento

2. **SARSA**: Aprende que durante a exploração existe risco de cair, então desenvolve uma política que considera essa possibilidade, resultando em um caminho mais seguro

3. **Robustez**: O agente SARSA apresentou comportamento mais robusto e aplicável ao mundo real, pois sua política considera a possibilidade de ações exploratórias

## 3. Diferenças Gerais entre Q-Learning e SARSA

### Diferenças Fundamentais

#### Q-Learning (Off-policy)

**Equação de atualização:**
```
Q(s,a) ← Q(s,a) + α[r + γ max(Q(s',a')) - Q(s,a)]
```

**Características:**
- **Off-policy**: Aprende a política ótima enquanto segue outra política (ε-greedy)
- Usa `max Q(s',a')` - assume sempre a melhor ação no próximo estado
- Aprende a política ótima independente de como explora
- Comportamento mais "otimista" e propenso a assumir riscos
- Convergência geralmente mais rápida no início

#### SARSA (On-policy)

**Equação de atualização:**
```
Q(s,a) ← Q(s,a) + α[r + γ Q(s',a') - Q(s,a)]
```

**Características:**
- **On-policy**: Aprende a política que está realmente seguindo
- Usa `Q(s',a')` - considera a ação que será realmente tomada
- Aprende levando em conta a exploração
- Comportamento mais "conservador" e avesso a riscos
- Curva de aprendizado mais estável e previsível

### Comportamento dos Agentes Treinados

Os agentes podem convergir para **políticas diferentes**, especialmente em ambientes com riscos:

| Aspecto | Q-Learning | SARSA |
|---------|-----------|--------|
| **Caminho escolhido** | Matematicamente ótimo | Mais seguro |
| **Consideração de risco** | Ignora durante aprendizado | Considera durante aprendizado |
| **Aplicação prática** | Ambientes determinísticos | Ambientes com incerteza |

### Curvas de Aprendizado

**Em ambientes simples** (ex: Taxi-v3):
- As curvas tendem a convergir para valores semelhantes após muitas iterações
- Diferenças principais estão na velocidade e estabilidade da convergência

**Em ambientes com riscos** (ex: CliffWalking-v1):
- Q-Learning mostra mais variação nas recompensas
- SARSA apresenta curva mais estável
- Políticas finais podem ser significativamente diferentes

## Tabela Comparativa

| Característica | Q-Learning | SARSA |
|----------------|------------|-------|
| **Tipo** | Off-policy | On-policy |
| **Fórmula** | `Q(s,a) + α[r + γ max Q(s',·) - Q(s,a)]` | `Q(s,a) + α[r + γ Q(s',a') - Q(s,a)]` |
| **Comportamento** | Otimista/Arriscado | Conservador/Seguro |
| **Convergência Taxi** | Mais rápida inicialmente | Mais estável |
| **Cliff Walking** | Caminho curto (arriscado) | Caminho longo (seguro) |
| **Variância** | Alta durante treinamento | Baixa durante treinamento |
| **Exploração** | Não afeta aprendizado da política ótima | Afeta a política aprendida |
| **Melhor uso** | Ambientes determinísticos | Ambientes estocásticos |

## Conclusão

A escolha entre Q-Learning e SARSA depende das características específicas do problema:

### Quando usar Q-Learning

- Busca pela política absolutamente ótima
- Ambiente é determinístico ou tem baixo risco
- Aceitável ter mais variância durante o treinamento
- A exploração durante o treinamento não afeta o resultado final
- Velocidade de convergência inicial é prioritária

### Quando usar SARSA

- Segurança é uma prioridade
- Ambiente tem riscos significativos ou é estocástico
- Importante considerar a política de exploração durante o treinamento
- Necessidade de comportamento mais previsível e robusto
- Estabilidade durante o treinamento é importante

### Insights dos Experimentos

Nossos experimentos demonstraram claramente que:

1. **Q-Learning é mais "agressivo"**: Busca o caminho teoricamente ótimo, mesmo que arriscado na prática
2. **SARSA é mais "conservador"**: Evita riscos e aprende políticas mais seguras
3. **Diferença na implementação**: A principal diferença está em considerar a próxima ação que será realmente tomada (SARSA) versus a melhor ação possível (Q-Learning) durante a atualização da Q-table
4. **Trade-off fundamental**: Optimalidade teórica (Q-Learning) vs. Robustez prática (SARSA)

### Aplicações Práticas

- **Robótica**: SARSA pode ser preferível para evitar danos ao equipamento
- **Jogos**: Q-Learning pode encontrar estratégias mais agressivas e eficientes
- **Sistemas de controle**: SARSA oferece mais segurança em ambientes críticos
- **Simulações**: Q-Learning pode explorar soluções ótimas sem restrições de segurança

---

**Nota técnica**: Os experimentos utilizaram o framework Gymnasium (successor of OpenAI Gym) para os ambientes `Taxi-v3` e `CliffWalking-v1`.
