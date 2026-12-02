import streamlit as st
import pandas as pd
import numpy as np
import scipy.stats as stats
import plotly.express as px
import plotly.graph_objects as go
import random

# Page Configuration
st.set_page_config(
    page_title="AP Statistics Test-Prep Tutor",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for clean academic styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #4B5563;
        margin-bottom: 1.5rem;
    }
    .rubric-box {
        background-color: #F3F4F6;
        border-left: 5px solid #1E3A8A;
        padding: 15px;
        border-radius: 5px;
        margin-top: 10px;
    }
    .bluebook-toolbar {
        background-color: #E5E7EB;
        padding: 8px 12px;
        border-radius: 5px 5px 0 0;
        border: 1px solid #D1D5DB;
        font-family: monospace;
    }
</style>
""", unsafe_allow_html=True)

# Initialize Session State for Student Progress Tracking (Rule 25)
if "progress" not in st.session_state:
    st.session_state.progress = {
        "attempted": 0,
        "correct": 0,
        "history": []
    }
if "quiz_idx" not in st.session_state:
    st.session_state.quiz_idx = 0
if "quiz_submitted" not in st.session_state:
    st.session_state.quiz_submitted = False
if "frq_text" not in st.session_state:
    st.session_state.frq_text = ""

# Sidebar Navigation & Student Progress Profile
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/c/c3/Python-logo-notext.svg/1200px-Python-logo-notext.svg.png", width=40)
    st.title("AP® Stats Tutor")
    st.caption("Aligned with Current College Board CED & Digital Bluebook™")
    
    mode = st.radio(
        "Select Study Mode:",
        [
            "🎯 Diagnostic & Quiz Mode",
            "✍️ Digital FRQ & Bluebook™ Coach",
            "🧮 Interactive Distributions & Inference",
            "📋 AP Formula & Notation Reference"
        ]
    )
    
    st.divider()
    st.subheader("📈 Session Progress")
    attempted = st.session_state.progress["attempted"]
    correct = st.session_state.progress["correct"]
    acc = (correct / attempted * 100) if attempted > 0 else 0.0
    
    col1, col2 = st.columns(2)
    col1.metric("Questions", attempted)
    col2.metric("Accuracy", f"{acc:.0f}%")
    
    if st.session_state.progress["history"]:
        st.write("**Recent Topics:**")
        for item in st.session_state.progress["history"][-5:]:
            icon = "✅" if item["correct"] else "❌"
            st.caption(f"{icon} {item['topic']}")
            
    if st.button("Reset Progress"):
        st.session_state.progress = {"attempted": 0, "correct": 0, "history": []}
        st.session_state.quiz_idx = 0
        st.session_state.quiz_submitted = False
        st.rerun()

# Question Bank (Incorporating diagnostic & AP-style items)
QUIZ_QUESTIONS = [
    {
        "topic": "Exploring Data (Shape & Center)",
        "question": "A distribution of scores on a statistics exam is strongly skewed to the left. Which of the following relationships is most likely true for these test scores?",
        "options": [
            "(A) Mean < Median < Mode",
            "(B) Mode < Median < Mean",
            "(C) Mean = Median = Mode",
            "(D) Median < Mean < Mode",
            "(E) Standard Deviation > Variance"
        ],
        "answer": "(A) Mean < Median < Mode",
        "concept": "Non-resistance of the mean vs. resistance of the median.",
        "explanation": "In a left-skewed distribution, extreme low values in the left tail pull the non-resistant mean downward more than the resistant median, while the peak (mode) remains at the higher end. Thus, Mean < Median < Mode.",
        "distractor_note": "Option (B) describes a right-skewed distribution."
    },
    {
        "topic": "Selecting Inference Procedures",
        "question": "A researcher wants to compare the proportions of adults who support a new policy in two different cities. Independent random samples are selected from each city. Which of the following is the appropriate test procedure?",
        "options": [
            "(A) Matched-pairs t-test",
            "(B) Two-sample z-test for a difference in proportions",
            "(C) One-sample z-test for a proportion",
            "(D) Chi-square test of independence",
            "(E) Two-sample t-test for a difference in means"
        ],
        "answer": "(B) Two-sample z-test for a difference in proportions",
        "concept": "Procedure selection based on variable type (categorical) and number of independent samples (two).",
        "explanation": "The response variable is categorical (support vs. do not support), so we are comparing proportions. Because we have two independent random samples from two populations, a two-sample z-test for a difference in proportions is appropriate.",
        "distractor_note": "Option (E) applies to quantitative variables (means), not categorical proportions."
    },
    {
        "topic": "Sampling Distributions & CLT",
        "question": "The Central Limit Theorem states that as the sample size n increases, the sampling distribution of the sample mean x̄:",
        "options": [
            "(A) Becomes approximately Normal, regardless of the shape of the population.",
            "(B) Becomes highly skewed in the direction of the population parameter.",
            "(C) Has a standard deviation that approaches σ.",
            "(D) Has a mean that approaches nμ."
        ],
        "answer": "(A) Becomes approximately Normal, regardless of the shape of the population.",
        "concept": "Central Limit Theorem (CLT) for sample means.",
        "explanation": "For sufficiently large sample sizes (typically n ≥ 30), the sampling distribution of x̄ is approximately Normal regardless of the population distribution's shape, with mean μ and standard deviation σ / √n.",
        "distractor_note": "Option (C) is false because the standard deviation of x̄ is σ/√n, which approaches 0 as n increases."
    },
    {
        "topic": "Experimental Design & Scope of Inference",
        "question": "A psychologist recruits 100 volunteer children and randomly assigns 50 to read a story at 9 a.m. and 50 to read the same story at 3 p.m. The 3 p.m. group has a statistically significantly higher mean reading score (p = 0.002). Which conclusion is justified?",
        "options": [
            "(A) Reading at 3 p.m. causes higher reading scores for all children nationwide.",
            "(B) Reading at 3 p.m. causes higher reading scores for children similar to the volunteers in the study.",
            "(C) There is an association, but no causal conclusion can be made because volunteers were used.",
            "(D) The null hypothesis is proven false because the p-value is less than 0.05."
        ],
        "answer": "(B) Reading at 3 p.m. causes higher reading scores for children similar to the volunteers in the study.",
        "concept": "Random assignment vs. Random sampling (Scope of Inference).",
        "explanation": "Random assignment to treatments allows us to establish a cause-and-effect relationship. However, because the subjects were volunteers rather than a random sample from a larger population, we can only generalize to children similar to those in the study.",
        "distractor_note": "Option (D) uses definitive language ('proven'), which is never valid in AP Statistics."
    },
    {
        "topic": "Interpreting P-values & Conclusions",
        "question": "In a significance test of H₀: p = 0.22 versus Hₐ: p > 0.22, a student obtains a p-value of 0.023. Which is the most accurate interpretation of this p-value?",
        "options": [
            "(A) The probability that the null hypothesis p = 0.22 is true is 0.023.",
            "(B) The probability that the alternative hypothesis p > 0.22 is true is 0.977.",
            "(C) Assuming the true proportion is 0.22, the probability of observing a sample proportion at least as large as the one obtained by chance alone is 0.023.",
            "(D) 2.3% of the population uses the app more than expected."
        ],
        "answer": "(C) Assuming the true proportion is 0.22, the probability of observing a sample proportion at least as large as the one obtained by chance alone is 0.023.",
        "concept": "Definition of a p-value.",
        "explanation": "A p-value is a conditional probability: P(statistic as extreme or more extreme | H₀ is true). It is NEVER the probability that H₀ or Hₐ is true.",
        "distractor_note": "Options (A) and (B) represent the most common AP Statistics misconception regarding p-values."
    }
]

# ---------------------------------------------------------
# MODE 1: DIAGNOSTIC & QUIZ MODE
# ---------------------------------------------------------
if mode == "🎯 Diagnostic & Quiz Mode":
    st.markdown('<div class="main-header">AP Statistics Diagnostic & Practice Quiz</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Test your conceptual understanding, procedure selection, and statistical reasoning.</div>', unsafe_allow_html=True)

    q_idx = st.session_state.quiz_idx % len(QUIZ_QUESTIONS)
    q = QUIZ_QUESTIONS[q_idx]

    st.info(f"**Question {q_idx + 1} of {len(QUIZ_QUESTIONS)}** | **Topic:** {q['topic']}")
    st.markdown(f"### {q['question']}")

    choice = st.radio("Choose your answer:", q["options"], key=f"radio_{q_idx}", index=None)

    col1, col2, col3 = st.columns([1, 1, 3])
    with col1:
        submit_btn = st.button("Check Answer", type="primary", disabled=(choice is None or st.session_state.quiz_submitted))
    with col2:
        next_btn = st.button("Next Question ➡️")

    if submit_btn and choice is not None:
        st.session_state.quiz_submitted = True
        is_correct = (choice == q["answer"])
        st.session_state.progress["attempted"] += 1
        if is_correct:
            st.session_state.progress["correct"] += 1
        st.session_state.progress["history"].append({"topic": q["topic"], "correct": is_correct})
        st.rerun()

    if st.session_state.quiz_submitted:
        if choice == q["answer"]:
            st.success(f"**Correct!** {q['answer']}")
        else:
            st.error(f"**Not quite.** You selected {choice}. The correct answer is **{q['answer']}**.")
        
        with st.expander("📖 Tutor Breakdown & AP Exam Strategy", expanded=True):
            st.markdown(f"**Concept Tested:** {q['concept']}")
            st.markdown(f"**Reasoning:** {q['explanation']}")
            st.markdown(f"**Common Pitfall:** {q['distractor_note']}")

    if next_btn:
        st.session_state.quiz_idx += 1
        st.session_state.quiz_submitted = False
        st.rerun()

# ---------------------------------------------------------
# MODE 2: DIGITAL FRQ & BLUEBOOK™ COACH
# ---------------------------------------------------------
elif mode == "✍️ Digital FRQ & Bluebook™ Coach":
    st.markdown('<div class="main-header">Digital FRQ & Bluebook™ Response Coach</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Practice typing AP-quality free responses using College Board Digital Response Guidelines (2027 Bluebook™ format).</div>', unsafe_allow_html=True)

    frq_choice = st.selectbox(
        "Select an AP-Style Free-Response Prompt:",
        [
            "FRQ 1: Inference for a Population Proportion (1-Prop Z-Test)",
            "FRQ 2: Normal Distribution & Z-Score Interpretation",
            "FRQ 3: Random Variable Expected Value & Type I Error"
        ]
    )

    if "FRQ 1" in frq_choice:
        prompt_text = """
        **Prompt:** Research indicates that 22% of high school students in Country W use a homework-help app at least once per week. 
        Karen is an AP Statistics student at a high school with more than 2,000 students. She believes the proportion of all students 
        at her school who use the app at least once per week is greater than 0.22. She selects a simple random sample (SRS) of 130 students 
        from her school and finds that 38 use the app at least once per week.
        
        **Task:** Perform an appropriate significance test at the $\alpha = 0.05$ level to determine if there is convincing statistical evidence 
        to support Karen's belief. *(Remember: State, Plan, Do, Conclude!)*
        """
        checklist = [
            "Named procedure: One-sample z-test for a population proportion",
            "Hypotheses stated: H₀: p = 0.22 and Hₐ: p > 0.22",
            "Parameter defined in context: p = true proportion of all students at Karen's school who use the app at least once per week",
            "Random condition checked: SRS of 130 students stated",
            "10% condition checked: 130 ≤ 0.10(2,000) = 200",
            "Large Counts checked using p₀: 130(0.22) = 28.6 ≥ 10 and 130(0.78) = 101.4 ≥ 10",
            "Test statistic & p-value reported: z ≈ 1.99, p-value ≈ 0.0233",
            "Conclusion in context with non-definitive language: Since p-value (0.0233) < α (0.05), reject H₀. Convincing statistical evidence that the true proportion is greater than 0.22."
        ]
        model_solution = """
        **1. State (Procedure, Hypotheses, Parameter):**
        We will conduct a **one-sample z-test for a population proportion**.
        * $H_0: p = 0.22$
        * $H_a: p > 0.22$
        where $p$ = the true proportion of all students at Karen's high school who use the app to help with homework at least once per week. Significance level: $\alpha = 0.05$.

        **2. Plan (Conditions):**
        * **Random:** The data come from a simple random sample of 130 students at Karen's school.
        * **Independence (10% Condition):** Since sampling without replacement from a finite population, we check $n \le 0.10N$. Because $130 \le 0.10(2,000) = 200$, observations can be treated as independent.
        * **Normal (Large Counts):** Using the null value $p_0 = 0.22$, expected successes $np_0 = 130(0.22) = 28.6 \ge 10$ and expected failures $n(1-p_0) = 130(0.78) = 101.4 \ge 10$. Thus, the sampling distribution of $\hat{p}$ is approximately Normal.

        **3. Do (Calculations):**
        Sample proportion: $\hat{p} = \frac{38}{130} \approx 0.2923$
        $$z = \frac{0.2923 - 0.22}{\sqrt{\frac{0.22(1 - 0.22)}{130}}} \approx 1.99$$
        $$\text{p-value} = P(Z > 1.99) \approx 0.0233$$

        **4. Conclude (In Context):**
        Because the p-value of $0.0233$ is less than $\alpha = 0.05$, we reject $H_0$. There is convincing statistical evidence that the true proportion of all students at Karen's high school who use the app to help with homework at least once per week is greater than 0.22.
        """
    elif "FRQ 2" in frq_choice:
        prompt_text = """
        **Prompt:** A random variable $X$ representing exam completion times (in minutes) follows a Normal distribution with mean $\mu = 50$ 
        and standard deviation $\sigma = 8$. 
        
        **Task:** Calculate the z-score for an observation of $X = 66$ minutes, state its interpretation in context, and determine the 
        proportion of students who take longer than 66 minutes.
        """
        checklist = [
            "Formula and substitution shown: z = (66 - 50) / 8",
            "Correct z-score calculated: z = 2.0",
            "Interpretation in context: An exam completion time of 66 minutes is 2.0 standard deviations above the mean completion time of 50 minutes.",
            "Upper-tail probability calculated: P(X > 66) = P(Z > 2.0) ≈ 0.0228"
        ]
        model_solution = """
        **1. Z-Score Calculation:**
        $$z = \frac{x - \mu}{\sigma} = \frac{66 - 50}{8} = \frac{16}{8} = 2.0$$

        **2. Interpretation in Context:**
        An exam completion time of 66 minutes is **2.0 standard deviations above** the mean exam completion time of 50 minutes.

        **3. Proportion Taking Longer Than 66 Minutes:**
        Using standard Normal distribution (`normalcdf(lower=66, upper=1E99, mean=50, sd=8)`):
        $$P(X > 66) = P(Z > 2.0) \approx 0.0228$$
        Approximately 2.28% of students take longer than 66 minutes to complete the exam.
        """
    else:
        prompt_text = """
        **Prompt:** In a 2017 survey, the mean number of bedrooms in newly built houses in Country B was 2.9. Rodney believes the mean 
        number of bedrooms in newly built houses in Country B was different in 2024. He will conduct a one-sample t-test for a population mean.
        
        **Task:** 
        (a) State the null and alternative hypotheses and define the parameter in context.
        (b) Explain, in context, what a Type I error would be for Rodney's hypothesis test.
        """
        checklist = [
            "Null hypothesis: H₀: μ = 2.9",
            "Alternative hypothesis (two-sided): Hₐ: μ ≠ 2.9",
            "Parameter defined in context: μ = true population mean number of bedrooms in newly built houses in Country B in 2024",
            "Type I error defined in context: Concluding that the population mean number of bedrooms in newly built houses in Country B in 2024 is not equal to 2.9, when in fact it actually is 2.9."
        ]
        model_solution = """
        **(a) Hypotheses & Parameter:**
        * $H_0: \mu = 2.9$
        * $H_a: \mu \ne 2.9$
        where $\mu$ = the true population mean number of bedrooms in newly built houses in Country B in 2024.

        **(b) Type I Error in Context:**
        A Type I error occurs when we reject a true null hypothesis. In this context, a Type I error would be finding convincing evidence that the population mean number of bedrooms in newly built houses in Country B in 2024 is different from 2.9 bedrooms, when in reality the true mean is still 2.9 bedrooms.
        """

    st.markdown(prompt_text)

    # Bluebook Special Character Helper Toolbar
    st.markdown("#### Bluebook™ Special Character Toolbar (Click to insert into response)")
    symbols = ["μ", "x̄", "p̂", "ŷ", "σ", "α", "β", "χ²", "≠", "≤", "≥", "±", "√"]
    cols = st.columns(len(symbols))
    for i, sym in enumerate(symbols):
        if cols[i].button(sym, key=f"sym_{i}"):
            st.session_state.frq_text += sym

    user_frq = st.text_area(
        "Your Digital FRQ Response Box (Autosaving simulation):",
        value=st.session_state.frq_text,
        height=220,
        placeholder="Type your response here using standard QWERTY keyboard equivalents (e.g., p-hat, mu, !=, sqrt()) or the symbol toolbar above..."
    )
    st.session_state.frq_text = user_frq

    if st.button("Evaluate My Response & View AP Scoring Rubric", type="primary"):
        if not user_frq.strip():
            st.warning("Please write your response in the box above before requesting feedback.")
        else:
            st.markdown("### 📝 AP-Style Self-Evaluation Checklist & Coaching")
            st.caption("Note: This is an AP-style coaching estimate to help you verify essential rubric components.")
            
            # Automated keyword heuristic check for immediate student coaching
            lower_resp = user_frq.lower()
            for item in checklist:
                st.checkbox(item, value=False)
            
            # Common AP Misconception Detector
            warnings_found = []
            if "prove" in lower_resp or "proven" in lower_resp:
                warnings_found.append("⚠️ **Definitive Language Alert:** Avoid words like 'prove' or 'proven'. Use 'convincing statistical evidence' instead.")
            if "accept h0" in lower_resp or "accept the null" in lower_resp:
                warnings_found.append("⚠️ **Hypothesis Decision Alert:** Never say 'accept the null hypothesis'. Say 'fail to reject H₀'.")
            if "probability that h0" in lower_resp or "probability the null" in lower_resp:
                warnings_found.append("⚠️ **P-Value Misconception Alert:** The p-value is NOT the probability that the null hypothesis is true.")
            
            for w in warnings_found:
                st.error(w)

            with st.expander("✅ View Full AP-Quality Model Solution", expanded=True):
                st.markdown(model_solution)

# ---------------------------------------------------------
# MODE 3: INTERACTIVE DISTRIBUTIONS & INFERENCE
# ---------------------------------------------------------
elif mode == "🧮 Interactive Distributions & Inference":
    st.markdown('<div class="main-header">Interactive Statistical Visualizer & Calculator</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Connect TI-84 / Desmos calculator procedures to visual sampling distributions and p-values.</div>', unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["Normal Distribution (normalcdf / invNorm)", "Binomial Distribution (binompdf / binomcdf)", "1-Prop Z-Test & Confidence Interval"])

    with tab1:
        st.subheader("Normal Distribution Explorer")
        col1, col2 = st.columns([1, 2])
        with col1:
            mu = st.number_input("Population Mean (μ):", value=50.0, step=1.0)
            sigma = st.number_input("Population SD (σ):", value=8.0, min_value=0.1, step=0.5)
            tail = st.selectbox("Area Type:", ["Left Tail P(X ≤ x)", "Right Tail P(X ≥ x)", "Between P(a ≤ X ≤ b)"])
            if tail == "Between P(a ≤ X ≤ b)":
                a = st.number_input("Lower Bound (a):", value=mu - sigma)
                b = st.number_input("Upper Bound (b):", value=mu + sigma)
                prob = stats.norm.cdf(b, mu, sigma) - stats.norm.cdf(a, mu, sigma)
                ti_cmd = f"normalcdf(lower={a}, upper={b}, μ={mu}, σ={sigma})"
            elif tail == "Left Tail P(X ≤ x)":
                x_val = st.number_input("Value (x):", value=mu + sigma)
                prob = stats.norm.cdf(x_val, mu, sigma)
                ti_cmd = f"normalcdf(lower=-1E99, upper={x_val}, μ={mu}, σ={sigma})"
            else:
                x_val = st.number_input("Value (x):", value=66.0)
                prob = 1 - stats.norm.cdf(x_val, mu, sigma)
                ti_cmd = f"normalcdf(lower={x_val}, upper=1E99, μ={mu}, σ={sigma})"
            
            st.metric("Calculated Probability / Area", f"{prob:.4f}")
            st.code(f"TI-84 Syntax:
{ti_cmd}", language="text")

        with col2:
            x_axis = np.linspace(mu - 4*sigma, mu + 4*sigma, 500)
            y_axis = stats.norm.pdf(x_axis, mu, sigma)
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=x_axis, y=y_axis, mode='lines', name='Normal Curve', line=dict(color='#1E3A8A', width=2)))
            
            if tail == "Between P(a ≤ X ≤ b)":
                x_fill = np.linspace(a, b, 200)
            elif tail == "Left Tail P(X ≤ x)":
                x_fill = np.linspace(mu - 4*sigma, x_val, 200)
            else:
                x_fill = np.linspace(x_val, mu + 4*sigma, 200)
                
            fig.add_trace(go.Scatter(
                x=np.concatenate([[x_fill[0]], x_fill, [x_fill[-1]]]),
                y=np.concatenate([[0], stats.norm.pdf(x_fill, mu, sigma), [0]]),
                fill='toself', fillcolor='rgba(59, 130, 246, 0.4)', line=dict(color='rgba(255,255,255,0)'),
                name=f'Area = {prob:.4f}'
            ))
            fig.update_layout(title=f"Normal Distribution N(μ={mu}, σ={sigma})", xaxis_title="X", yaxis_title="Density", height=380)
            st.plotly_chart(fig, use_container_width=True)

    with tab2:
        st.subheader("Binomial Distribution Explorer (BINS Conditions)")
        col1, col2 = st.columns([1, 2])
        with col1:
            n_bin = st.slider("Number of Trials (n):", min_value=1, max_value=50, value=20)
            p_bin = st.slider("Probability of Success (p):", min_value=0.01, max_value=0.99, value=0.10, step=0.01)
            k_bin = st.slider("Target Number of Successes (k):", min_value=0, max_value=n_bin, value=min(4, n_bin))
            
            mean_bin = n_bin * p_bin
            sd_bin = np.sqrt(n_bin * p_bin * (1 - p_bin))
            p_exact = stats.binom.pmf(k_bin, n_bin, p_bin)
            p_leq = stats.binom.cdf(k_bin, n_bin, p_bin)
            p_geq = 1 - stats.binom.cdf(k_bin - 1, n_bin, p_bin)
            
            st.write(f"**Mean ($\mu_X = np$):** {mean_bin:.2f} | **SD ($\sigma_X$):** {sd_bin:.3f}")
            st.write(f"• $P(X = {k_bin})$ = **{p_exact:.4f}**")
            st.write(f"• $P(X \le {k_bin})$ = **{p_leq:.4f}**")
            st.write(f"• $P(X \ge {k_bin})$ = **{p_geq:.4f}**")
            st.code(f"TI-84 Syntax:
P(X={k_bin}): binompdf(n={n_bin}, p={p_bin}, x={k_bin})
P(X≥{k_bin}): 1 - binomcdf(n={n_bin}, p={p_bin}, x={k_bin-1})", language="text")

        with col2:
            k_vals = np.arange(0, n_bin + 1)
            pmf_vals = stats.binom.pmf(k_vals, n_bin, p_bin)
            colors = ['#EF4444' if k >= k_bin else '#93C5FD' for k in k_vals]
            fig_bin = go.Figure(data=[go.Bar(x=k_vals, y=pmf_vals, marker_color=colors)])
            fig_bin.update_layout(
                title=f"Binomial Distribution B(n={n_bin}, p={p_bin}) — Red bars show P(X ≥ {k_bin})",
                xaxis_title="Number of Successes (X)",
                yaxis_title="Probability P(X = k)",
                height=380
            )
            st.plotly_chart(fig_bin, use_container_width=True)

    with tab3:
        st.subheader("One-Proportion Z-Test & Confidence Interval Simulator")
        c1, c2, c3, c4 = st.columns(4)
        p0 = c1.number_input("Null Proportion (p₀):", value=0.22, min_value=0.01, max_value=0.99, step=0.01)
        x_succ = c2.number_input("Sample Successes (x):", value=38, min_value=0, step=1)
        n_samp = c3.number_input("Sample Size (n):", value=130, min_value=1, step=1)
        alt_hyp = c4.selectbox("Alternative Hypothesis:", ["p > p₀", "p < p₀", "p ≠ p₀"])

        if x_succ <= n_samp:
            p_hat = x_succ / n_samp
            # Conditions check
            exp_succ = n_samp * p0
            exp_fail = n_samp * (1 - p0)
            st.markdown("#### 1. Large Counts Condition Check (Using $p_0$ for Significance Test)")
            cond_ok = (exp_succ >= 10) and (exp_fail >= 10)
            if cond_ok:
                st.success(f"✅ Condition Met: $np_0 = {exp_succ:.1f} \ge 10$ and $n(1-p_0) = {exp_fail:.1f} \ge 10$. Sampling distribution of $\hat{{p}}$ is approximately Normal.")
            else:
                st.warning(f"⚠️ Condition NOT Met: $np_0 = {exp_succ:.1f}$ and $n(1-p_0) = {exp_fail:.1f}$ (both must be $\ge 10$).")

            se_null = np.sqrt(p0 * (1 - p0) / n_samp)
            z_stat = (p_hat - p0) / se_null
            if alt_hyp == "p > p₀":
                p_val = 1 - stats.norm.cdf(z_stat)
            elif alt_hyp == "p < p₀":
                p_val = stats.norm.cdf(z_stat)
            else:
                p_val = 2 * (1 - stats.norm.cdf(abs(z_stat)))

            # 95% CI uses p_hat
            se_ci = np.sqrt(p_hat * (1 - p_hat) / n_samp)
            ci_low = p_hat - 1.96 * se_ci
            ci_high = p_hat + 1.96 * se_ci

            res1, res2, res3, res4 = st.columns(4)
            res1.metric("Sample Proportion (p̂)", f"{p_hat:.4f}")
            res2.metric("Test Statistic (z)", f"{z_stat:.2f}")
            res3.metric("P-Value", f"{p_val:.4f}")
            res4.metric("95% Confidence Interval", f"({ci_low:.3f}, {ci_high:.3f})")

            st.info(f"**AP-Style Conclusion (at α = 0.05):** Because the p-value of **{p_val:.4f}** is {'less' if p_val < 0.05 else 'greater'} than $\alpha = 0.05$, we **{'reject' if p_val < 0.05 else 'fail to reject'} $H_0$**. There is **{'convincing' if p_val < 0.05 else 'not convincing'} statistical evidence** for $H_a$ ({alt_hyp}).")
        else:
            st.error("Number of successes (x) cannot exceed sample size (n).")

# ---------------------------------------------------------
# MODE 4: AP FORMULA & DIGITAL NOTATION REFERENCE
# ---------------------------------------------------------
elif mode == "📋 AP Formula & Notation Reference":
    st.markdown('<div class="main-header">AP Statistics Formula & Bluebook™ Keyboard Guide</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Official College Board Digital Response Equivalencies & Core Statistical Formulas.</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("⌨️ Bluebook™ Digital Keyboard Equivalencies")
        st.caption("Per College Board 2027 AP Statistics Digital Response Guidelines:")
        notation_df = pd.DataFrame({
            "Statistical Symbol": ["μ (Population Mean)", "x̄ (Sample Mean)", "p̂ (Sample Proportion)", "ŷ (Predicted Value)", "σ (Population SD)", "H₀ / Hₐ (Hypotheses)", "≠ (Not Equal)", "≤ / ≥", "± (Plus/Minus)", "√x (Square Root)"],
            "QWERTY Keyboard Option": ["mu", "x-bar", "p-hat", "y-hat", "sigma", "H_0 / H_a", "!= or =/=", "<= / >=", "+/-", "sqrt(x)"]
        })
        st.table(notation_df)
        st.warning("**AP Exam Tip:** Never write a confidence interval using a hyphen like `2.5-5.5` (which looks like subtraction). Always write `(2.5, 5.5)` or `from 2.5 to 5.5`.")

    with col2:
        st.subheader("📐 Key AP Statistics Formulas")
        st.markdown("""
        * **Standardized Score (z-score):** $z = \frac{\text{value} - \text{mean}}{\text{standard deviation}}$
        * **Sample Mean & SD:** $\bar{x} = \frac{\sum x_i}{n}$, $\quad s_x = \sqrt{\frac{\sum (x_i - \bar{x})^2}{n-1}}$
        * **Least-Squares Regression Line:** $\hat{y} = a + bx$, where $b = r\frac{s_y}{s_x}$ and $a = \bar{y} - b\bar{x}$
        * **Binomial Mean & SD:** $\mu_X = np$, $\quad \sigma_X = \sqrt{np(1-p)}$
        * **Sampling Distribution of $\hat{p}$:** $\mu_{\hat{p}} = p$, $\quad \sigma_{\hat{p}} = \sqrt{\frac{p(1-p)}{n}}$
        * **Sampling Distribution of $\bar{x}$:** $\mu_{\bar{x}} = \mu$, $\quad \sigma_{\bar{x}} = \frac{\sigma}{\sqrt{n}}$
        * **General Test Statistic:** $\text{test statistic} = \frac{\text{statistic} - \text{parameter}}{\text{standard error}}$
        * **General Confidence Interval:** $\text{statistic} \pm (\text{critical value}) \times (\text{standard error})$
        * **Chi-Square Statistic:** $\chi^2 = \sum \frac{(\text{Observed} - \text{Expected})^2}{\text{Expected}}$
        """)
