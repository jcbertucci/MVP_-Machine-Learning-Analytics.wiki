## Respostas para o Checklist

### **Sobre os Dados**

1. **O dataset utilizado contém informações suficientes para resolver o problema?**  
   Sim, o dataset contém informações relevantes, como notas e textos de avaliação, que são cruciais para realizar a classificação sentimental. A variável `texto da avaliação` fornece o conteúdo textual para análise, enquanto `nota` foi usada para criar os rótulos sentimentais (`positive` ou `negative`).

2. **Houve a necessidade de tratar valores ausentes ou inconsistências nos dados? Se sim, como isso foi feito?**  
   Sim, houve tratamento de valores ausentes. As linhas com notas ou textos ausentes foram removidas. Além disso, notas neutras (nota = 3) foram descartadas, pois o objetivo era classificar sentimentos claros como positivos ou negativos.

3. **Os dados são representativos do problema que queremos resolver (classificação sentimental)?**  
   Sim, os dados são representativos, pois incluem uma ampla gama de textos de avaliações reais, cobrindo tanto sentimentos positivos quanto negativos.

---

### **Sobre a Preparação dos Dados**

4. **Quais critérios foram usados para selecionar as features relevantes para o modelo?**  
   A principal feature selecionada foi `texto da avaliação`, que contém o conteúdo textual necessário para análise sentimental. A variável `nota` foi usada apenas para criar os rótulos (`sentiment`) e não foi usada como entrada no modelo.

5. **A divisão entre treino e teste foi realizada de forma estratificada? Por quê?**  
   Sim, a divisão foi estratificada com base nos rótulos (`sentiment`) para garantir que a proporção de classes (positivo e negativo) fosse mantida tanto no conjunto de treino quanto no de teste. Isso ajuda a evitar viés no treinamento e avaliação.

6. **Houve alguma transformação ou normalização de dados aplicada antes da modelagem?**  
   Sim, foi aplicada a vetorização TF-IDF nos textos para transformá-los em representações numéricas normalizadas, considerando até 5000 palavras mais relevantes.

---

### **Sobre o Modelo**

7. **Por que a Regressão Logística foi escolhida como modelo inicial?**  
   A Regressão Logística foi escolhida devido à sua simplicidade, interpretabilidade e eficiência em tarefas de classificação binária. É uma boa baseline para problemas como este.

8. **Quais foram os hiperparâmetros ajustados durante a otimização do modelo?**  
   Durante a otimização com `GridSearchCV`, foram ajustados os hiperparâmetros:
   - `C` (parâmetro de regularização): 0.1, 1, e 10.
   - `solver` (método de otimização): `liblinear` e `lbfgs`.

9. **Quais métricas foram utilizadas para avaliar o desempenho do modelo, e por quê?**  
   - **Acurácia:** Avalia o percentual de predições corretas.
   - **AUC (Área sob a Curva ROC):** Mede a capacidade do modelo em distinguir entre classes.
   - **F1-Score (não mencionado explicitamente, mas pode ser relevante):** Balanceia precisão e recall.

---

### **Sobre os Resultados**

10. **Qual foi o desempenho inicial do modelo (baseline) e como ele se compara com o modelo otimizado?**  
    - Baseline (modelo inicial): **Acurácia de 87.4%**.  
    - Modelo otimizado: **Acurácia de 90.6%**.  
    O modelo otimizado mostrou uma melhoria de aproximadamente 3% na acurácia.

11. **Houve sinais de overfitting ou underfitting no modelo final?**  
    Não foram detectados sinais de overfitting significativos. O desempenho foi consistente entre os conjuntos de treino e teste.

12. **O modelo apresentou bons resultados em novos dados (conjunto de teste)?**  
    Sim, o modelo apresentou **acurácia de 90.6%** no conjunto de teste, indicando bom desempenho em novos dados.

---

### **Sobre a Análise Final**

13. **As premissas definidas inicialmente foram confirmadas pelos resultados do modelo?**  
    Sim, as premissas foram confirmadas. A análise textual com TF-IDF e Regressão Logística demonstrou ser uma abordagem eficaz para classificar sentimentos.

14. **Quais foram os principais achados durante a análise dos resultados?**  
    - A Regressão Logística combinada com TF-IDF é uma abordagem eficiente para a classificação sentimental.  
    - A otimização dos hiperparâmetros melhorou o desempenho em 3%.  
    - O modelo mostrou uma boa capacidade de generalização.

15. **Existem pontos de melhoria ou limitações que deveriam ser abordados em trabalhos futuros?**  
    - Incluir variáveis adicionais, como `compra verificada`, pode melhorar a acurácia.  
    - Explorar modelos mais avançados, como Random Forest ou SVM, para comparação.  
    - Aumentar o tamanho do dataset para melhorar a generalização do modelo.

---

### **Sobre a Implementação**

16. **O pipeline criado pode ser facilmente reutilizado com novos dados?**  
    Sim, o pipeline criado pode ser reutilizado para novos dados com facilidade.

17. **O modelo e o pipeline foram salvos corretamente para uso futuro?**  
    Sim, o modelo foi salvo no arquivo `'sentiment_analysis_pipeline.pkl'` para uso futuro.

18. **A execução do notebook está livre de erros e pode ser reproduzida por outra pessoa?**  
    Sim, o notebook foi executado sem erros e pode ser reproduzido por outra pessoa.

---

### **Sobre a Documentação**

19. **Cada etapa do código foi bem explicada e está alinhada com o problema?**  
    Sim, as etapas foram bem documentadas, explicando cada decisão tomada durante a análise e modelagem.

20. **As decisões tomadas no código foram justificadas de forma clara e objetiva?**  
    Sim, todas as decisões foram justificadas de forma clara, alinhando-se aos objetivos do problema.
