# Amazon-FC-Analysis
# Amazon FC Employee Sentiment & Topic Analysis
 
An analysis pipeline examining employee sentiment and thematic concerns at Amazon Fulfillment Centers, drawing on employee reviews and discussion data scraped from Reddit and YouTube. The project combines topic modeling and sentiment analysis with statistical testing to surface and validate specific workplace themes — including standout findings around bereavement leave and pregnancy accommodations.
 
## Overview
 
Public reviews and discussion of large-scale employers are abundant but unstructured — scattered across review sites, subreddits, and video comment sections, with no consistent way to identify which concerns are widespread versus anecdotal. This project builds a pipeline to:
 
1. **Collect** employee-generated text data at scale from multiple public sources
2. **Discover** latent themes in that data using topic modeling
3. **Quantify** sentiment associated with each theme
4. **Test** whether observed differences between groups/themes are statistically meaningful, not noise
## Data Collection
 
- **Reddit**: Collected via the Arctic Shift API (a tool for accessing archived Reddit data)
- **YouTube**: Comment scraping from relevant videos (e.g., FC employee vlogs, news coverage, review videos)
- Infrastructure required troubleshooting around API access patterns and rate limits across both sources before a reliable collection pipeline was in place
## Methodology
 
### Topic Modeling — BERTopic
Reviews and comments were run through **BERTopic** in two passes:
- **First pass**: broad topic discovery across the full corpus
- **Second pass**: refinement/subdivision of large or noisy topics identified in the first pass, to surface more specific themes
This two-pass approach helped avoid both overly broad topics (that hide meaningful subtopics) and overly fragmented ones (that split a single real concern into noise).
 
### Sentiment Analysis — VADER
**VADER** (Valence Aware Dictionary and Sentiment Reasoner) was used to score sentiment at the review/comment level, allowing sentiment to be aggregated and compared across the topics discovered by BERTopic.
 
### Statistical Validation
To ensure observed patterns were meaningful rather than artifacts of sample size or chance:
- **Chi-square tests** for association between categorical variables (e.g., topic prevalence across groups)
- **Cohen's d** to quantify effect size for sentiment differences between groups, not just statistical significance
- **95% Wilson confidence intervals** for proportion estimates, chosen over normal-approximation intervals for better accuracy on smaller or skewed samples
