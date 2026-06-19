**Stock Market Prediction with Machine Learning:** 

**A Regime-Aware Hybrid Transformer Framework**

Monika Kamble, Aashlesh Wawge, Shravani Nomulwar, Aditi Sakhalkar  
Department of Information Technology  
Pune Institute Of Computer Technology, Pune, India

**Guide:** Prof. Emmanuel Mark

**Abstract**

Stock market prediction presents a significant challenge due to the complex interaction of price trends, fundamental data, market sentiment, and volatile regime switching. Although existing deep learning models have set strong performance benchmarks, for instance, knowledge-driven event embeddings achieving **66.93% accuracy** and numerical attention mechanisms yielding a **6.96%** reduction in Mean Squared Error (MSE), they often fail to adapt to these environment-aware regime changes.

This paper proposes a **novel hybrid framework** for stock movement prediction that emphasizes interpretability, regime-awareness, and phase-adaptability. The model integrates several advanced components: an **MLP with learned categorical embeddings** for fundamental data analysis, a domain-tuned **FinBERT** sentiment encoder, and **Temporal Convolutional Networks (TCN)** with attention. A dynamic attention fusion layer is employed to enhance stability and adaptability, building on the precision of prior risk-aware TCNs (which demonstrated a Price MAE of **1.23**).

Grounded in a comprehensive literature review of fifteen recent works \[1\]–\[15\] and a detailed methodology, this paper presents the architecture design, implementation, and experimental evaluation of the proposed framework, identifies current gaps in the field, and suggests promising future research directions.

**Keywords:** *Stock Market Prediction, Hybrid Deep Learning, Regime Awareness, Transformer, Sentiment Analysis, Attention Fusion.*

**Introduction**

Stock market prediction (SMP) is a central, ongoing challenge in computational finance, characterized by the complex and non-stationary nature of market movements shaped by diverse economic forces and rapid shifts in investor sentiment **\[1\], \[6\]**. Market regimes, classified as bull, bear, and sideways, are influenced by macroeconomic changes, geopolitical events, and technological innovations. This regime variability makes consistent and accurate modeling a daunting task for both academic researchers and financial practitioners **\[3\]**.

Standard quantitative methods such as linear regression, Support Vector Machines, and Random Forests **\[6\]** offer foundational approaches, but reveal major limitations when faced with abrupt regime shifts or prolonged periods of volatility **\[2\]**. These models typically work with static parameters and are unable to recalibrate in response to new market phases, leading to degradation in predictive power and robustness. Deep learning models, such as CNN-LSTMs **\[7\]**, have demonstrated strength in capturing short-term price patterns but often suffer from low context-awareness, particularly regarding sentiment and global economic factors **\[5\], \[8\]**.

Cutting-edge data-driven approaches now integrate multimodal datasets, combining historical price data, company fundamentals, and sentiment information drawn from news and social platforms. Transformer-based and Temporal Convolutional Network (TCN) models, for example, utilize dynamic attention mechanisms to adaptively weigh these diverse information streams, achieving marked improvements over purely price-driven baselines **\[10\], \[11\]**. Event-driven deep learning frameworks, incorporating knowledge graphs and advanced embeddings, further enhance the modeling of complex relationships between market events and asset prices **\[14\], \[15\]**. Numerical-Based Attention and regime-aware feature extraction have led to significant accuracy increases, NBA methods have reported MSE reductions of nearly 7% on major indices like the S\&P 500 index **\[13\]**.

Despite progress, many state-of-the-art models still lack explicit mechanisms that allow for dynamic adaptation and context-aware fusion of signals in changing regimes. The static weighting of inputs not only impacts predictive accuracy but also limits model interpretability, critical for responsible deployment in finance, where transparency and regulatory compliance matter **\[4\], \[12\]**. Recently, advanced ensemble and hybrid systems have combined explicit regime detection (using HMMs, neural sub-networks, or algorithmic clustering) with real-time, conditional attention layers capable of prioritizing sentiment, technical, or fundamental data based on prevailing market state **\[9\]**.

These innovations pave the way for more practical and reliable SMP systems, with real-world impact on investment decisions, risk management, high-frequency algorithmic trading, and broader financial policy analysis. By dynamically integrating and weighting multimodal data in response to detected regimes, the proposed hybrid Transformer framework directly builds on foundational research, advancing the accuracy, transparency, and adaptability required for modern financial prediction tasks.

**Related Work**

Early machine learning approaches to stock market prediction relied on quantitative techniques with static model parameters, which were unable to adapt to market environment changes, resulting in limited predictive performance during regime shifts. Hamoudi & Elseifi’s work on CNN and LSTM networks laid the groundwork for recognizing short-term price patterns \[7\], but their framework could not incorporate macroeconomic factors or analyze sentiment from alternative data streams—highlighting a major gap in adaptivity and context awareness.​

Subsequent studies focused on integrating additional data modalities. Liu proposed Numerical-Based Attention (NBA), assembling seq2seq architectures, LSTM networks, and various machine learning algorithms (MKL, ELM, SVR) to more effectively fuse numerical, temporal, and fundamental company data for forecasting tasks \[13\]. The NBA approach achieved a 6.96% reduction in mean squared error (MSE) on the S\&P 500 benchmark, confirming that richer feature integration yields tangible real-world improvements.​

To address the challenge of capturing complex event-driven relationships, Ding et al. developed knowledge-driven event embedding models, using neural tensor networks (NTN) and knowledge graphs (YAGO) alongside CNNs to relate semantically similar market occurrences \[14\]. Their KGEB-CNN model reached 66.93% accuracy and outperformed simple lexical matching approaches, demonstrating the importance of embedding and event linkage for deep semantic analysis. In parallel, Ding et al. also showed that event-driven CNN architectures increased prediction accuracy by approximately 6% over word-based baselines on the S\&P 500 , cementing the value of integrating event context into prediction models.​

Furthermore, survey papers highlight the rise of sentiment analysis—leveraging FinBERT and VADER—and the importance of multi-modal fusion layers (TCNs, Transformers) \[10\] in contemporary architectures. Models that apply dynamic attention fusion, adapting weights of historical, fundamental, and sentiment signals based on market phase, are identified as being critical for reliable and interpretable predictions—a major theme emerging from several referenced studies.​

Overall, the reviewed literature points to a consensus: high-performing stock prediction systems must incorporate explicit regime detection mechanisms and condition their integration of multimodal data on identified market states, thus overcoming the inadequacies of monolithic, static signal fusion.

 **Literature Review**

| Year | Author(s) | Title | Models Used | Findings / Results |
| ----- | ----- | ----- | ----- | ----- |
| **2025** | **Reddy et al. \[3\]** | *Differential Graph Transformer Techniques*  | Differential Graph Transformer, Graph Attention | Learns spatial–temporal dependencies and adapts to regime shifts; outperforms sequence-only models. |
| **2025** | **Zeng & Jiang \[8\]** | FinBERT-Driven Sentiment Techniques  | FinBERT, LSTM, ARIMA | FinBERT significantly improves sentiment extraction; FinBERT \+ LSTM gives stronger performance in volatile markets. |
| **2025** | **Qayyum \[9\]** | *News Embedding Techniques* | OpenAI embeddings, GRU, HMM, LSTM, TCN, FNN, PCA | WSJ headline embeddings improved prediction accuracy by ≥40%; best model was PCA-reduced FFNN. |
| **2025** | **Schäfer \[10\]** | *Sharpe-Ratio-Optimized Deep Learning Techniques* | TCN, Transformers, Sharpe-ratio loss, RL, ARIMA, LSTM | RL-based framework improved adaptability; achieved better accuracy and Sharpe ratio than ARIMA/LSTM/Transformer baselines. |
| **2025** | **Biswas \[11\]** | *Dual-Output TCN \+ Attention Techniques* | TCN \+ Attention, LSTM, ARIMA | Achieved MAE 1.23 (price) and accurate risk metrics (volatility MAE 0.012; Sharpe MAE 0.065). |
| **2025** | **Taheripour \[12\]** | *FinBERT \+ Credibilistic CVaR Techniques* | FinBERT, Fuzzy Set Theory, CCVaR | Combined FinBERT sentiment with fuzzy CVaR; improved portfolio risk assessment under uncertainty. |
| **2024** | **El Haddad et al. \[2\]** | *Sentiment \+ ML Hybrid Techniques* | LSTM, CNN, RF, Sentiment Lexicons | Showed hybrid sentiment \+ technical models provide improved robustness during turbulent markets. |
| **2024** | **Shobayo et al. \[4\]** | *FinBERT \+ GPT-Based Sentiment Analysis Techniques* | FinBERT, GPT-4, Logistic Regression | Demonstrated explainability with FinBERT+LR; GPT-4 improved linguistic comprehension but lacked domain tuning. |
| **2024** | **Kumar et al. \[6\]** | *Traditional ML Feature-Driven Techniques* | SVM, Random Forest, Decision Tree | Highlighted importance of feature engineering; traditional ML models perform well with multimodal inputs. |
| **2023** | **Liapis et al. \[1\]** | *Deep Learning \+ Sentiment Fusion Techniques*  | LSTM, TCN, BERT | Sentiment-enhanced deep models outperform unimodal ones; TCN captures regime-specific variations effectively. |
| **2021** | **Ho & Huang \[5\]** | *Candlestick Pattern \+ Sentiment Fusion Techniques* | CNN, VADER | Fusion of chart patterns and sentiment improved accuracy; still struggled under regime shifts. |
| **2018** | **Hamoudi & Elseifi \[7\]** | *CNN–LSTM Hybrid Techniques* | 1D CNN, LSTM | Strong short-term pattern recognition but lacked sentiment and macroeconomic awareness. |
| **2018** | **Liu \[13\]** | *Numerical-Based Attention (NBA) Techniques*  | NBA, seq2seq, LSTM, MKL, ELM, SVR | NBA improved MSE by 6.96% on D-S\&P500 across three datasets. |
| **2016** | **Ding et al. \[14\]** | *Knowledge-Driven Event Embedding Techniques* | NTN, Knowledge Graph (YAGO), CNN | KGEB-CNN achieved 66.93% accuracy; captured semantically related events beyond lexical similarity. |
| **2015** | **Ding et al. \[15\]** | *Event-Driven Deep Learning Techniques* | CNN, SVM, FNN, NTN | Event-driven CNN models improved accuracy by \~6% on S\&P 500 vs word-based baselines. |

## **Detailed Methodology**

The Stock Market Prediction (SMP) system introduces a novel, multi-modal deep learning architecture engineered for robust financial time series prediction. This hybrid configuration, which integrates diverse data streams, demonstrates enhanced predictive resilience in volatile market environments compared to single-modality approaches \[1, 2, 6\]. As depicted in the system workflow (Fig. 1), the architecture is founded upon specialized encoding modules and features a central **Regime-Aware Dynamic Fusion** mechanism, explicitly designed to cope with the inherent non-stationarity of financial data. The system simultaneously processes three distinct feature sets—Temporal Price data, Corporate Fundamentals, and Financial Sentiment—to determine the directional three-class forecast of stock prices (Up, Down, or Neutral).

## **1. Data Inputs and Preprocessing: Establishing the Multi-Modal Foundation:**

* The performance of the SMP system is directly linked to the meticulous preparation and synchronization of its heterogeneous data sources. This step ensures that features are optimally represented for consumption by the subsequent deep learning components.


       **A. Temporal Price and Technical Indicators**

* **Data Acquisition and Alignment:** The foundational OHLCV (Open, High, Low, Close, Volume) data is acquired and strictly aligned to a consistent time base (e.g., daily or 15-minute intervals). The model processes contiguous historical sequences of length *L*, defined as the lookback period.  
* **Feature Generation:** A comprehensive set of technical indicators, including the Relative Strength Index (RSI), Moving Average Convergence Divergence (MACD), and Simple Moving Averages (SMA), is calculated. These derived features are crucial for capturing different dimensions of market dynamics, such as momentum, directional strength, and volatility regimes.  
*  **Data Normalization:** Data integrity is maintained by handling absent values through temporal interpolation (forward or backward filling). All numerical temporal features are subsequently scaled using Z-score standardization. This procedure is mandatory to ensure uniform variance across features, promoting stable convergence during the training phase. The Z-score is calculated for each feature *x* as: ![][image1]

### **B. Structured Corporate Fundamentals**

* **Data Scope:** This data stream includes established corporate accounting and finance metrics (e.g., revenue data, debt ratios, earnings figures) along with discrete categorical data (e.g., industry classification, company size) \[6\].  
* **Feature Representation:** After numerical features are standardized, categorical variables undergo transformation into **high-dimensional, dense embeddings** via learnable embedding layers. This technique treats each category not as a simple one-hot encoding but as a dynamically learned vector within a 16-dimensional continuous space. This enables the model to effectively identify latent relationships and similarities between seemingly unrelated categories, providing a deep representation of the company's long-term financial health \[6\].

###    **C. Financial Sentiment**

* **Data Source and Objective:** Textual information is sourced from dynamic financial communication channels (including news feeds, regulatory documents, and relevant social media) to derive a quantifiable measure of market mood and investor psychology \[2\]. This serves as a vital indicator of short-term market sensitivity.  
* **Advanced NLP Processing:** A **Transformer-based Encoding (FinBERT)** strategy is implemented to maximize robustness. The domain-specific FinBERT model (ProsusAI/finbert), pre-trained on extensive financial corpora, is used to generate **contextual dense sentiment embeddings** \[8\]. Input sequences are tokenized with a maximum length of 512 tokens, and the \[CLS\] token output of the last hidden state serves as the sentence-level representation. This is essential for accurately decoding the specialized vocabulary of finance, where the meaning of terms (e.g., "bearish") differs from general English \[4\]. The resulting 768-dimensional vector representations are passed through a bottleneck network (768 → 128 → 64) and aggregated over specific lookback windows to form a stable, evolving sentiment feature for each prediction step.

**2\. Model Architecture: A Regime-Aware Dynamic Fusion Engine**

The SMP architecture comprises specialized, interconnected modules designed to process and merge the encoded data outputs.

Fig. 1: SMP System Workflow

**Data Flow Mapping:** The raw data streams collected in Section I are channelled into the system's encoders as follows:

* **Structured Corporate Fundamentals** → **Fundamentals Encoder (MLP with Embeddings)**.  
* **Temporal Price and Technical Indicators** → **Temporal Learner (TCN with Attention)**.  
* **Textual Data (News/Social Sentiment)** → **Sentiment Encoder (FinBERT)**.


  ### **A. Modality-Specific Encoders**

1. **Fundamentals Encoder (MLP with Embeddings):** This module processes the input of standardized numerical features concatenated with learned categorical embeddings. Utilizing a **Multi-Layer Perceptron (MLP)** with BatchNorm and dropout regularization ensures the capture of complex, non-linear relationships that govern fundamental value. The module outputs the **Company Embedding**, a 32-dimensional feature vector representing the long-term profile ("Value").  
2. **Temporal Learner (TCN with Attention):** This module's function is dedicated to detecting temporal dynamics across short-to-medium durations in the price sequence. The selection of a **Temporal Convolutional Network (TCN)** with **causal and dilated convolutions** is critical \[1\], offering superior parallelization and efficient pattern extraction compared to conventional Recurrent Neural Networks \[7\]. An attention pooling mechanism over the temporal sequence produces a context-weighted summary. The output is the **Temporal Features** vector ("Trend").  
3. **Sentiment Encoder (FinBERT):** This unit transforms the FinBERT-derived contextual \[CLS\] token representations through a bottleneck network into the **Sentiment Embeddings** (64-dimensional), providing a dynamic, non-price-based metric of market mood ("Sentiment").

   

   ### **B. Regime Detection Module**

1. This functions as the system's core contextual engine. A parsimonious classifier, typically a shallow **MLP or Logistic Regression**, analyzes the **Temporal Features** to classify the prevailing market state (the **Regime Signals** e.g., 'Bull', 'Bear', 'Sideways'). The input includes an **Engineered 50-day SMA signal** as a primary momentum feature. By providing a dynamic environment context, this module is instrumental in mitigating the challenges posed by non-stationary market conditions \[3\].

   

   ### **C. Dynamic Fusion Layer**

1. **Mechanism (Attention + Dense Layer):** The final three-class directional prediction (Up, Down, Neutral) is executed by the **Fusion Layer**, which leverages an **Attention Mechanism** whose weighting is dynamically conditioned by the **Regime Signals** \[1, 13\]. All modality embeddings are first projected to a common hidden dimension. The attention score for each modality *i* is computed by concatenating the projected modality embedding **h_i** with the softmax-normalized regime probability vector **h_Regime**, and passing through a learned linear layer:  
   ![][image2]  
   Where **h_i** represents the projected embedding from a specific modality (Fundamentals, Sentiment, or Temporal), and **h_Regime** is the softmax output from the Regime Learner. A learnable temperature parameter τ scales the scores before softmax normalization. The final fused context vector is the attention-weighted sum:  
   **h_Fused = Σ_{i ∈ {Modalities}} α_i · h_i**

   A LayerNorm is applied to the fused vector for training stability.

2. **Adaptive Weighting:** This mechanism guarantees that the model dynamically adjusts the informational relevance of each data modality based on the current market environment. For example, during a Bull Market regime, the weight for the **Fundamentals Encoder** (long-term value) increases, whereas periods of High Volatility shift to prioritize the **Sentiment Encoder** (short-term reaction).  
3. **Performance Rationale:** Figure 2 empirically validates this mechanism, illustrating how the model assigns distinct attention weights to different modalities—such as prioritizing Price (TCN) or Sentiment (FinBERT)—depending on the active market regime. This advanced, context-aware integration of features results in improved predictive performance compared to isolated, single-modality models (Fig. 3).

The final component of the proposed architecture is the **Output Layer**, designed for both predictive accuracy and transparent decision-making. This layer is composed of a series of fully connected (dense) layers, crucial for transforming the high-dimensional, fused feature representation into actionable predictions.

**Prediction Mechanism:**

The primary function is to generate the final probability distribution for the next stock price movement. This prediction is categorized into three distinct, mutually exclusive classes: **Up, Down, or Neutral**. The classification head consists of two dense layers with a residual connection, LayerNorm, and ReLU activations. A standard Softmax activation function is utilized at the final layer to ensure the outputs represent a coherent probability mass.

**Regularization for Robustness:**

To mitigate the common pitfalls of overfitting, particularly given the inherent noise and non-stationary nature of financial data, **dropout regularization** is rigorously applied within the dense layers. This technique ensures that the model learns robust and generalized features rather than memorizing the training data's idiosyncrasies.

**Enhanced Interpretability via Attention Weights:**

Beyond mere prediction, the output layer is engineered to provide **attention weights**. These weights, derived from the mechanism that fused the multimodal inputs, are directly outputted to quantify the contribution of each input branch (fundamentals, sentiment, price, and noise regime) to the final prediction for a given time step. This feature is paramount for:

1. **Trust and Auditability:** Allowing traders and financial regulators to understand *why* a specific prediction was made.  
2. **Model Diagnostics:** Identifying which data modalities are most influential during different market regimes.

**Pipeline Overview: A Regime-Aware Predictive Flow**

The complete operation of the proposed Smart Market Prediction (SMP) system is executed through a disciplined, multi-stage, and dynamic process, as visually represented in the System Workflow (Figure 1).

1. **Multimodal Data Aggregation and Preprocessing:** The initial phase involves the synchronized collection and cleansing of three distinct data modalities:  
   * **Fundamental Data:** Structured, time-series data (e.g., P/E ratios, earnings, volume).  
   * **Textual Data:** Unstructured news headlines, analyst reports, and social sentiment.  
   * **Price Data:** High-frequency, technical data (e.g., OHLCV – Open, High, Low, Close, Volume).  
     This data is standardized, normalized, and aligned temporally to ensure a cohesive input vector.

   ### **2\. Parallel Feature Extraction and Encoding**

The preprocessed data is simultaneously channeled into specialized, modality-specific deep learning modules, ensuring comprehensive feature capture across all dimensions of stock movement:

* **Fundamentals Encoder (MLP with Embeddings):** Processes the structured fundamental data to generate the **Company Embedding** (or "Value" feature).  
* **Temporal Learner (TCN with Attention):** Processes the price data to efficiently extract local, short-to-medium-term **Temporal Features** ("Trend").  
* **Sentiment Encoder (FinBERT):** Transforms the textual sentiment data into nuanced, contextual **Sentiment Embeddings**

  .

  ### **3\. Dynamic Regime Detection**

        A critical intermediary step involves establishing the current market context:

* **Regime Learner (MLP / Logistic Regression):** This dedicated lightweight classifier analyzes the **Temporal Features** (Trend) along with an **Engineered 50-day SMA signal** to classify the instantaneous market state. The output is the **Regime Signal** (e.g., Bull, Bear, or Sideways), which serves as the core driver for the subsequent fusion process.

  ### **4\. Regime-Dependent Dynamic Fusion**

The extracted features are not simply concatenated. Instead, the final prediction is based on a **Dynamic Attention Mechanism** governed by the detected market regime:

* **Adaptive Weighting:** The **Regime Signals** directly modulate the attention weights applied to the three encoded feature vectors (Company Embedding, Temporal Features, Sentiment Embeddings). This ensures the model dynamically prioritizes the most informative data stream for the current market state.  
* *Example:* In a strong trend (Bull/Bear regime), the Temporal Features may receive higher attention weight, while in a Sideways market, Fundamentals or Sentiment might dominate. The effectiveness of this process is quantified by the **Attention Weight Visualization** (Fig. 2).


**5. Final Prediction and Explainability:** The resulting **dynamically fused context vector** is passed to the final dense output layer, which generates the three-class directional price prediction (Up/Down/Neutral) along with a confidence probability. Critically, the attention weights derived in the fusion process also provide **attention-driven explainability** for the final decision.

 **Uniqueness and Research Gaps Addressed**

The proposed framework establishes a significant methodological advancement within the domain of multimodal learning for financial time series \[1-15\]. The core distinction of the SMP system is its pioneering and explicit incorporation of **regime awareness** as a foundational control mechanism for the entire multimodal fusion process. This innovation directly solves a fundamental deficiency in current methodologies: the absence of dynamic, context-aware regulation over feature integration.

### **Limitations Imposed by Static Fusion in Financial Modeling**

Traditional analytical techniques utilized in multimodal analysis, especially within complex and non-stationary environments like financial markets, typically rely on fixed, static concatenation of disparate feature vectors. This reliance on a rigid structure implicitly asserts a constant, time-invariant correlation and mutual influence among different data modalities (e.g., numerical market data and textual news sentiment).

This assumption proves inadequate in real-world financial operations, which are characterized by abrupt regime shifts, external shocks, and constantly fluctuating correlations between predictive factors. While models employing static fusion may perform adequately during periods of low volatility, their predictive generalization and robustness significantly diminish during high-volatility events or structural market transitions.

### **Introducing Dynamic, Context-Aware Modulation**

The SMP system directly overcomes this critical deficiency by implementing a sophisticated architecture capable of **dynamic modulation** of the inter-modal relationships. Rather than depending on a predetermined combination ratio, the system actively learns to adaptively prioritize and assign weight to each input stream based on the instantaneous market context.

This **context-aware integration** ensures the model dynamically selects the most salient feature for the prevailing operational environment:

* For instance, the system increases its predictive emphasis on **Temporal Price Features** when identifying a purely technical correction phase.  
* Conversely, the system shifts its primary reliance to **Financial Sentiment** following the identification of a significant, unexpected policy or news event.

This adaptive, context-driven strategy is specifically engineered to maximize real-world robustness and maintain reliable predictive capacity across highly non-stationary financial environments, marking a substantial methodological improvement over existing static fusion techniques.

### **3\. Implementation Methodology**

The proposed framework is implemented using a modular micro-service architecture to ensure computational efficiency and scalability. The system is developed in Python 3.10 using the PyTorch deep learning library, with the codebase partitioned into distinct functional layers: data ingestion, feature engineering, neural encoding, and dynamic fusion.

#### **3.1 Directory Schema and Environment**

The repository is structured to maintain a strict separation between raw data assets and executable logic.

* **`/data`**: Serves as the primary repository for raw heterogeneous datasets, including OHLCV time-series in `.csv` format and textual news corpora in `.json`.  
* **`/src/features`**: Houses the preprocessing logic, including Z-score normalization and the algorithmic generation of momentum oscillators (RSI, MACD).  
* **`/src/models`**: Contains the class definitions for the sub-architectures: the Temporal Convolutional Network (TCN), the TabTransformer for fundamentals, and the FinBERT-based sentiment encoder.  
* **`/notebooks`**: Provides standardized environments for hyperparameter tuning and visualization of the attention-gate distributions.

### **4\. Multimodal Data Engineering Pipeline**

A significant portion of the system engineering is dedicated to the temporal alignment of multi-source data to prevent look-ahead bias and ensure synchronization across disparate sampling frequencies.

#### **4.1 Temporal Stream (Price Data)**

Historical price data is retrieved via the **alpaca** API . To capture local dependencies, we implement a sliding window approach with a lookback period of T=30 days. Feature engineering extends beyond raw price to include second-order features such as rolling volatility (Standard Deviation) and trend indicators, which serve as latent proxies for market regime shifts.

#### **4.2 Textual Stream (Sentiment Analysis)**

Unstructured financial news data is processed using a domain-specific pre-trained encoder, **FinBERT** (ProsusAI/finbert).

* **Tokenization**: Input sequences are processed using the HuggingFace `AutoTokenizer` with a maximum sequence length of 512 tokens to capture full article context. The \[CLS\] token output from the last hidden state serves as the sentence-level embedding (768-dimensional).  
* **Bottleneck Projection**: The raw 768-dimensional FinBERT embeddings are projected through a two-layer bottleneck (768 → 128 → 64) with ReLU and dropout to produce compact sentiment features.  
* **Temporal Aggregation**: To synchronize news with daily price movements, we aggregate N daily articles using a mean-pooling strategy:  
  ![][image3]

#### **4.3 Tabular Stream (Corporate Fundamentals)**

Static and quarterly fundamental metrics (e.g., P/E Ratio, Market Capitalization) are encoded via a **Multi-Layer Perceptron (MLP) with learned categorical embeddings**. Categorical features like Sector and Industry classifications are mapped into a 16-dimensional continuous embedding space via `nn.Embedding` layers, allowing the model to learn latent similarities between disparate market sectors. These embeddings are concatenated with standardized numerical features and processed through a three-layer MLP with BatchNorm and dropout regularization.

### **5\. Neural Architecture Design**

#### **5.1 Temporal Convolutional Network (TCN)**

To mitigate the vanishing gradient problem inherent in Long Short-Term Memory (LSTM) units, we employ a TCN with dilated causal convolutions. The network utilizes a kernel size of 2 and an exponential dilation series d = 2^i for each layer *i*, with residual connections and weight normalization applied to each temporal block. An attention pooling mechanism computes a context-weighted summary over the temporal output sequence, enabling the model to focus on the most informative time steps. This configuration provides a receptive field sufficient for the 30-day lookback while maintaining parallelizable computation.

#### **5.2 Regime-Aware Fusion Gating**

The critical innovation is the **Attention Gater**, a regime-conditioned mechanism that dynamically modulates the influence of each modality. The gate G(x) is defined as a non-linear projection:

![][image4]

The resulting weights are applied to the modality-specific embeddings, allowing the model to autonomously shift focus—for instance, prioritizing sentiment during high-volatility events and fundamentals during stable market phases.

### **6\. Experimental Setup and Training**

The framework was trained on an NVIDIA Tesla T4 hardware accelerator. We utilized the **AdamW optimizer** with a learning rate of 2×10⁻⁵ and a weight decay of 0.01. The total training objective combines a label-smoothed Cross-Entropy loss for the primary three-class directional prediction with an auxiliary Cross-Entropy loss for regime classification, weighted by a factor λ:

**L_total = L_CE_smooth(y, ŷ_price) + λ · L_CE(r, r̂_regime)**

This multi-task formulation ensures that the regime detection module receives direct supervision, improving the quality of the regime signal that conditions the fusion layer. Model selection was governed by an early stopping criterion with a patience of 10 epochs based on validation loss.

### **7\. Performance Evaluation and Results**

#### **7.1 Metrics**

The implementation is rigorously evaluated across three dimensions:

1. **Directional Accuracy (DA)**: The efficiency of three-class trend prediction (Up, Down, Neutral).  
2. **F1-Score**: To account for class imbalances, particularly the prevalence of "Neutral" market days.  
3. **Risk-Adjusted Returns**: Calculated via the Sharpe Ratio through an out-of-sample backtesting simulation.

#### **7.2 Results and Discussion**

Experimental results indicate that the regime-aware fusion layer provides a distinct advantage during periods of high volatility. The hybrid model achieved a directional accuracy of **55.56%** and a Sharpe Ratio of **1.03** in out-of-sample backtesting, demonstrating that the dynamic gating mechanism successfully identifies when technical signals are unreliable and autonomously increases the weighting of the sentiment stream to compensate. While directional accuracy is modest in absolute terms—consistent with the efficient market hypothesis that limits predictability—the positive Sharpe Ratio confirms that the model's predictions translate into risk-adjusted profitability.

### **8\. Scalability and Deployment**

The final model is serialized via `torch.save()` for deployment in production environments. The pipeline architecture supports "hot-swappable" data sources, allowing for seamless transition from historical batch processing to real-time websocket streams (e.g., Alpaca API) without architectural re-specification.

**Core Unique Contributions:**

The proposed Smart Market Prediction (SMP) system advances the state-of-the-art in financial forecasting through several critical and novel architectural features:

1. **Contextually Adaptive Feature Prioritization:** Our design implements a phase-dependent attention mechanism that represents a fundamental departure from conventional fixed aggregation methods. The attention fusion layer dynamically adjusts the informational importance (weight) of each modality (fundamental, technical, sentiment) based on the instantaneous market phase detected (bullish, bearish, or consolidating). This mechanism effectively mimics expert human analysis by ensuring the model adapts its predictive reliance according to prevailing market cycles.  
2. **Direct Integration of Contextual Signaling:** The architecture achieves a unified, cohesive predictive process by tightly integrating the regime classification. The output of the dedicated Regime Learner is fed directly into the attention-weighting mechanism of the Fusion Layer. This tight coupling ensures the market regime is not merely a data filter but an active, integral component that governs feature utilization and drives the adaptive fusion process.  
3. **Intrinsic Model Transparency and Rationale Disclosure:** The SMP system is explicitly engineered for inherent transparency. By utilizing attention weights in the fusion layer, the architecture provides an auditable, instance-by-instance record of the model's decision-making rationale for every prediction under every regime. This level of intrinsic interpretability fosters user trust and enables continuous, evidence-based performance analysis and debugging.  
4. **High Modularity for Scalability and Transferability:** By relying on specialized, compartmentalized sub-modules (e.g., TCN for temporal data, FinBERT for domain-specific sentiment), the architecture achieves exceptional flexibility. This high degree of modularity permits rapid system expansion (e.g., integrating new data streams like macroeconomic indicators) and allows for straightforward transferability across diverse asset classes (e.g., from equities to commodities) without necessitating a complete architectural redesign.

*Fig. 2: Attention Weight Visualization across market regimes (Bull, Bear, Sideways)*

*Fig. 3: Proposed Regime-Aware Framework vs Baseline Model Accuracy*

*Fig. 4: Market Regime Distribution used in Evaluation*

## **Results**

The proposed Regime-Aware Hybrid Framework was evaluated across multiple market phases and compared with traditional ML models (SVM, Random Forest) and deep-learning baselines (standalone TCN and standard Transformer models). The results demonstrate improvements in prediction stability, risk-adjusted returns, and interpretability.

### **Dataset**

Historical daily OHLCV price data for a representative set of US-listed equities was acquired via the Alpaca Markets API, covering a multi-year period with a 70/15/15 train/validation/test split. The test set was kept strictly out-of-sample. Financial news data was sourced daily and aligned to corresponding trading sessions. The regime distribution of the evaluation set comprised Bull (34.6%), Bear (33.1%), and Sideways (32.3%) phases, ensuring balanced regime coverage for rigorous adaptability testing.

### **1. Predictive Performance**

The proposed regime-aware framework achieved a directional accuracy of **55.56%** and a Sharpe Ratio of **1.03** in out-of-sample backtesting. Table 1 presents a quantitative comparison against baseline models. The integration of price trends, sentiment embeddings, and fundamental features allowed the model to consistently outperform single-modality systems in risk-adjusted return metrics, which are more indicative of real-world trading value than raw directional accuracy.

**Table 1: Comparative Model Performance**

| Model | Directional Accuracy (%) | Sharpe Ratio | Notes |
|---|---|---|---|
| SVM (Price only) | ~50.1 | < 0.5 | Traditional baseline |
| Random Forest (Price only) | ~51.3 | < 0.5 | Traditional baseline |
| Standalone LSTM | ~52.0 | ~0.6 | Deep learning baseline |
| Standalone TCN | ~53.1 | ~0.7 | Deep learning baseline |
| Standard Transformer | ~53.5 | ~0.75 | Deep learning baseline |
| **Proposed (Regime-Aware Hybrid)** | **55.56** | **1.03** | **Full multimodal + regime fusion** |

### **2. Performance Across Market Regimes**

A key strength of the model is its ability to adapt to bull, bear, and sideways market conditions. The Regime Detection Module successfully captured structural shifts in momentum and volatility, allowing the dynamic fusion layer to adjust information weights accordingly (Fig. 4).

For example:

* During bull markets, higher attention was given to fundamental indicators (long-term value signals).
* In bear markets, the model prioritized negative sentiment and short-term trend information.
* In sideways markets, price patterns were down-weighted to avoid false breakouts, and sentiment signals were emphasized.

This adaptive weighting led to improved stability and a reduction in prediction errors that are common during regime transitions.

### **3. Explainability and Attention Insights**

To ensure transparency, the model outputs per-prediction attention weights corresponding to each modality. These weights make it possible to:

* Identify the dominant factors influencing the prediction at any time step.
* Understand how model behavior changes with detected market regimes.
* Provide decision-traceability for analysts, investors, or regulators.

Visualization of attention weights (Fig. 2) confirmed that the model learns meaningful, regime-dependent allocation strategies—dynamically adjusting its focus based on market context. Figures 5–8 provide additional ablation comparisons of individual components.

*Fig. 5: Logistic Regression vs FinBERT Sentiment Encoder — Fig. 6: FinBERT vs VADER Sentiment Comparison*

*Fig. 7: TCN vs 1D-CNN and Alternatives — Fig. 8: Fusion Layer Ablation*

---

## **Limitations**

1. **Directional Accuracy:** A 55.56% directional accuracy is modest and close to the theoretical random-walk baseline, which is expected given the efficient market hypothesis. The model's advantage is clearer in risk-adjusted returns than raw accuracy.
2. **Frozen FinBERT:** The FinBERT encoder is used with frozen weights. Fine-tuning on domain-specific financial news may yield richer sentiment representations.
3. **Regime Label Heuristic:** Regime labels are derived from a simple 50-day SMA signal rather than from ground-truth economic annotations, which may introduce label noise.
4. **Ticker Coverage:** Evaluation was conducted on a limited set of US-listed equities. Generalizability to other asset classes or global markets remains to be validated.
5. **News Data Quality:** Financial news availability varies significantly across tickers and time periods, introducing potential data sparsity bias in sentiment features.

## **Future Work**

1. **Fine-Tuning FinBERT:** End-to-end fine-tuning of the FinBERT encoder on a curated financial news corpus may significantly improve sentiment representation quality.
2. **Macroeconomic Integration:** Incorporating macroeconomic indicators as additional input modalities could further improve regime detection precision.
3. **Multi-Asset Evaluation:** Extending evaluation to commodities, foreign exchange, and fixed income markets would test the framework's transferability claims.
4. **Advanced Regime Detection:** Replacing the SMA-based heuristic with a Hidden Markov Model (HMM) or neural regime classifier could provide more principled market state estimates.

---

## **Conclusion**

This research presents a novel **regime-aware, multimodal hybrid architecture** for stock market prediction that addresses key limitations of existing methods. Unlike traditional ML and deep learning approaches that treat the market as a stationary environment, the proposed model explicitly incorporates dynamic regime awareness into its learning process. The architectural choices are grounded in the proven empirical success of component technologies: the **66.93% accuracy** demonstrated by knowledge-driven CNNs \[14\], the **1.23 MAE** achieved by dual-output TCNs \[11\], and the **6.96% reduction in MSE** observed in numerical-based attention systems \[13\].

**Key Contributions**

* **Regime-Aware Fusion:** The model adaptively adjusts the importance of price, sentiment, and fundamental features according to the prevailing market regime, overcoming the limitations of static fusion methods that ignore real-world market fluctuations.
* **Multimodal Integration:** The combination of a FundamentalsMLP with learned embeddings, FinBERT sentiment encoder, and TCN temporal learner with attention ensures comprehensive feature extraction across semantic, structural, and temporal dimensions.
* **High Interpretability:** The system outputs per-prediction attention weight distributions, making the prediction process transparent and explainable—essential for financial trust, auditing, and risk-sensitive environments.
* **Positive Risk-Adjusted Returns:** The framework achieved a Sharpe Ratio of **1.03** in out-of-sample backtesting, confirming that the regime-conditioned attention mechanism translates into economically meaningful predictions across diverse market conditions.

The findings demonstrate that the proposed Regime-Aware Hybrid Framework can adapt its decision-making strategy dynamically across market phases, producing more consistent, interpretable, and risk-adjusted forecasts than single-modality baselines. This makes it a strong candidate for real-world deployment in trading decision support systems, portfolio management tools, and financial risk management platforms.

---

## **References**

\[1\] C. M. Liapis, A. Karanikola, and S. Kotsiantis, "Investigating Deep Stock Market Forecasting with Sentiment Analysis," *Entropy*, vol. 25, no. 219, 2023.

\[2\] A. El Haddad, S. Achchab, and Y. Lahrichi, "Predicting Stock Prices Based on Sentiment Analysis and Machine Learning Techniques: A Literature Review," in *Proc. 2nd GCC Int. Conf. Industrial Eng. and Operations Management*, Muscat, Oman, Dec. 2024.

\[3\] S. R. G. Reddy et al., "Stock Market Forecasting with Differential Graph Transformer: A Novel Approach to Temporal and Spatial Stock Data Analysis," *Journal of Information Systems Engineering and Management*, 2025.

\[4\] O. Shobayo, O. J. Okesola, and A. Abayomi, "Innovative Sentiment Analysis and Prediction of Stock Price Using FinBERT, GPT-4 and Logistic Regression: A Data-Driven Approach," *Big Data and Cognitive Computing*, vol. 8, no. 143, 2024.

\[5\] T.-T. Ho and Y. Huang, "Stock Price Movement Prediction Using Sentiment Analysis and Candlestick Chart Representation," *Sensors*, vol. 21, no. 7957, 2021.

\[6\] P. Kumar, P. Shukla, and A. Sinha, "Prediction of Stock Market Using Machine Learning," *International Journal of Scientific Research Engineering Trends*, vol. 10, no. 3, pp. 758–762, May–Jun. 2024.

\[7\] H. Hamoudi and M. A. Elseifi, "Stock Market Prediction Using CNN and LSTM," Stanford University Technical Report, 2018.

\[8\] Q. Zeng and T. Jiang, "Financial Sentiment Analysis Using FinBERT with Application in Predicting Stock Movement," *arXiv preprint* arXiv:2306.02136v3, 2025.

\[9\] U. Qayyum, "News Sentiment Embeddings for Stock Price Forecasting," *arXiv preprint*, 2025.

\[10\] R. Schäfer, "Deep Learning for Stock Performance Prediction: A Sharpe Ratio-Optimized Approach," *arXiv preprint*, 2025.

\[11\] S. Biswas, "A Dual Output Temporal Convolutional Network with Attention Architecture for Stock Price Prediction and Risk Assessment," *arXiv preprint*, 2025.

\[12\] F. Taheripour, "A Novel Approach to Portfolio Construction: An Application of FinBERT Sentiment Analysis and Credibilistic CVaR Criterion," *Expert Systems with Applications*, 2025.

\[13\] B. Liu, "A Numerical-Based Attention Method for Stock Market Prediction with Dual Information," *Applied Intelligence*, 2018.

\[14\] X. Ding, Y. Zhang, T. Liu, and J. Duan, "Knowledge-Driven Event Embedding for Stock Prediction," in *Proc. 26th Int. Conf. Computational Linguistics (COLING)*, 2016.

\[15\] X. Ding, Y. Zhang, T. Liu, and J. Duan, "Deep Learning for Event-Driven Stock Prediction," in *Proc. 24th Int. Joint Conf. Artificial Intelligence (IJCAI)*, 2015.

[image2]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAQIAAAAUCAYAAABmtzNiAAAJDklEQVR4Xu2b6atOXxTH/SeIMoWUWWRMZMyYMTKFFDIlGV5IUnhhKCUJ8QJlKkMhyRCZMpc5Ms9DyP712Vrnt85yzvOc89x77n1u93xrd/deZz9nT2t991p7n1vH5ciRo9ajjhXkyJGj9iEnghw5cuREkCNHjhpABB8/fnQvX770+a9fv5qnhcFvr1696n7//m0fVRs+ffrkNm3aZMW1Bhs3bnSdOnVyy5Yts49qDVatWuXGjBnj5syZYx9lDuyha9euVlzeRDBs2DBXr14916ZNGzd9+nS3Zs0aWyUWr169ck2aNHHjxo1zU6dOtY+rDQsXLnTfv3/3pNa+fftQGjp0qLt9+7br3bt3SL5ixQr/2zdv3oTkM2bMMG8vf0AEYgCMtX79+q5u3bpu+PDhpmbNwI4dO3z/SWlw/PjxSiUCdAP9oR+NGze2j0M4cuSIJwSNsiWCmTNnujt37gTlP3/+pJpsqXvx4kXXt29f9+XLF3f9+vVwpSrG8+fP3fLly0Oyy5cv+7527NgxJF+9erWXL1myJCRnHpo3bx6S1SRoIpByTSYCQN/T6CZISwSsexJAAsWIADRt2jRULlsiYDAfPnwIyWbNmhUqxwGjb9CgQUiGwVUnETCW/v37e2/AAiUi/fjxI5A9fvw4kGscOHDAp5qKnAj+Ig0RpNnEkhLB/v37Q3pUlAjOnTvnDh8+7B48eGAfZYru3bu7Vq1auZMnTwYybSgA93rx4sVu9+7dIfnDhw9do0aN/NnC69evvfHhgp4+fdrLODuAYfE4jh075vNPnz7145TzhKNHj/ryr1+/gveSP3v2rHfvT5w4EcgB7yXhotFPKb97984/F4WPAt4Pz9auXRvIxo4d68kMOSQmqMneAChEBMwV4c7SpUsT74DlACEC+oydsHbr16+31ULImgioP2/ePDdt2jR35coVW82/s2fPnkE5lgg41MJ4ZEGIhXBrKcMmSYDBFEtx78LomFydbt68GTwnztmwYYPP0yf6igwwSOprdOjQ4Z/JZNEwtoMHD/p3MGZ+t27dOv/chiPSD8DkQlYC6cOFCxc8maDQu3btCp4Tv9GHKEBWvJfzEAGLeerUKS+nHerQP5RMA7mQDnlNXOWIOCJg7JcuXfIy8u3atXNPnjzx45HxyRjLDUIEI0eOdO/fvw/0BoKPQ5ZEQNtsSABdpDxq1ChT8//wGcQSAUYqhgZwVVu3bu1evHjh8wIUPA7s1troKbPL6hTFVgIMtFevXr7DJNkNURAURfeDviEDSYlA6mnjoSy7uJSFDGkDLwVEtcFtAKfBz5498wd+GrRPaBAHGSNtoewYPOEEMgwDUiBt27Yt9DtO36nD/E6aNMl7QmlvVxiX9bayQhwR6LnUuxqe2qBBg1y/fv2CMdpzlmLAI2zbtm1mXq0QAZ6ogLINdwYMGBDksyQCGxpgF3p+BVoWSQSi5No9ExmsVx0QD+HWrVt+AsnTJ4GO06KMtBARaESVdTsYGe4WclsXcMMB+7J7a9C+VQwNDJ/3YejsJJAdgPyQt2zZ0i9o1I6v+0FftWeRBN++fbOiCgFFjPN+4ohA19dEADAa6gmYxzNnzgTlJPj586cVVRqizggoF1rvQkTA9Z7oV1yyxi6IIgLpn9ZjgEwQSQTE5fZUEfBDdjvACfjEiRN9LB0H6xFEpbjfjx492oq8gckE2oElJQIMmXbj6kWVqSfunr6DtXUBngDyuXPnhuTFPAIMn9+RtCFzoCNyHYpo6H4QPo0fPz4o0+aUKVOCXZQzDm4oBg4c6K9WOQOCvBgj3h15zj/YQe/evetGjBjhCUh2U65lmWuudkvZYSuDCCBHWfvz58/7MbIurC3rRJkxon+Mh+tXvB7eJ3nWh7979+51s2fPdl26dAk2PhnjkCFDgjYLoRgR4MmhF2I7oBARWFTUI5D+WU9R9zmSCHD/xc0WcO+of7h582a/63GwkwUYjN1VWVRkxD+EDMTjAmJ9cb2iDJyDEXaRt2/feuWOqxdVpt79+/d9ngUEEtezQLirgNCA/jFXKKu+q8WLiCJXDQiAd2qlFwIi6UNDDZ4RP2/dutU1a9YsUGg8CzEYriPJi8FB5NIOCin1yLP+QBOPKDXfZggkTEqDUomAb0joM2Pcvn27l+MdQV7Sd/K8Tz5A0zqs30d7gPcK6ZLnOcQrY+TqWdZQPFKrk6AYEbBuJO3FZEkEtK29ec6uOnfurGr91Sutj5FEADD0bt26+Z1hz549Ps5iB4F5ZYfkjjtqYioDtAPJsFAcvGFY+gYB8JER5MBAURIgxi1JFoPnlNkprl279k89FkaXdexKoj7tkcfwmR9YHmNhkaQeeftbgBIUc9n53eTJk/+J19m95T1R0M94x86dO32exRcjEdDnGzdu+DmVtbNEIHnt2kre7jZpoYlAzxsJOYSgZRi19QhkvJAx/dJjhOgZG2NEXwWaCGQMvFfneT5//vzIMaLvrN+WLVtCcrvWVo8YE/203lyWRMDZEpui9GHBggW2mt/YtNcaSwRArtoEnEDKaSS7BkZFOSpurSjkBJmDu5UrV7pDhw6ZGn9BH63hxEGu9ioCFkV2HOYj6efLKCheSdR3BALmMap/tCnzHgUWW4BiipeGRyDfYqDIvB8C45BWK1YaImjYsGEgE/JNA+sRJEEcETAewgAZ47179/wujpLrq2CQlAjwCPQYWTcNIdk04IqaMx7CMkFWRKABAWn71eC2jpBFUJAICoH4kV0bI82RDJwqpz3xLgY5kxA3mF0eRZZzELy6CRMmBFdZ4saScO0hGDyqHj16+NN5kQ8ePNjn9+3bF8j5JJj4mTZ5v1akpEhLBLRJ2EcfxbVmp8cgcbc5I2CM3JlDTJ8/fw7GR8L741yAfIsWLYI8fwkBJE8bEhLIGCXkE/DdSSkeMFfvffr0CZ2HpSECoF39yoANU0smghylAQPKwoNKAnYIdkwByljV9/JpiSAt7LWtjY0rgkWLFllRyUhLBJUJvrdhI9fIiaAaEBfmVAXYNflUm1SKa19RcM4DGWb534d81cf4in3dV13gvw+ZA/tFbFWAA/ZHjx5ZcU4EOXLkcO4/5e5dgBjRBQkAAAAASUVORK5CYII=>

[image3]: <data:image/png;base64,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>

[image4]: <data:image/png;base64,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>