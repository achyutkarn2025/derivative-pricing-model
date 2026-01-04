import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm
import seaborn as sns
from datetime import datetime, timedelta
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# Set page configuration
st.set_page_config(
    page_title="Quantitative Finance Engine",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    </style>
""", unsafe_allow_html=True)

class AdvancedOptionsEngine:
    """Monte Carlo engine for exotic derivatives pricing with multiple stochastic models"""
    
    def __init__(self, S0, K, T, r, sigma, q=0):
        self.S0 = S0
        self.K = K
        self.T = T
        self.r = r
        self.sigma = sigma
        self.q = q
        
    def black_scholes_analytical(self, option_type='call'):
        """Analytical Black-Scholes formula for European options"""
        d1 = (np.log(self.S0/self.K) + (self.r - self.q + 0.5*self.sigma**2)*self.T) / (self.sigma*np.sqrt(self.T))
        d2 = d1 - self.sigma*np.sqrt(self.T)
        
        if option_type == 'call':
            price = self.S0*np.exp(-self.q*self.T)*norm.cdf(d1) - self.K*np.exp(-self.r*self.T)*norm.cdf(d2)
        else:
            price = self.K*np.exp(-self.r*self.T)*norm.cdf(-d2) - self.S0*np.exp(-self.q*self.T)*norm.cdf(-d1)
        
        return price, d1, d2
    
    def calculate_greeks(self, option_type='call'):
        """Calculate all option Greeks analytically"""
        price, d1, d2 = self.black_scholes_analytical(option_type)
        sqrt_T = np.sqrt(self.T)
        
        if option_type == 'call':
            delta = np.exp(-self.q*self.T) * norm.cdf(d1)
        else:
            delta = -np.exp(-self.q*self.T) * norm.cdf(-d1)
        
        gamma = np.exp(-self.q*self.T) * norm.pdf(d1) / (self.S0 * self.sigma * sqrt_T)
        vega = self.S0 * np.exp(-self.q*self.T) * norm.pdf(d1) * sqrt_T / 100
        
        if option_type == 'call':
            theta = (-self.S0*norm.pdf(d1)*self.sigma*np.exp(-self.q*self.T)/(2*sqrt_T) 
                    - self.r*self.K*np.exp(-self.r*self.T)*norm.cdf(d2)
                    + self.q*self.S0*np.exp(-self.q*self.T)*norm.cdf(d1)) / 365
        else:
            theta = (-self.S0*norm.pdf(d1)*self.sigma*np.exp(-self.q*self.T)/(2*sqrt_T)
                    + self.r*self.K*np.exp(-self.r*self.T)*norm.cdf(-d2)
                    - self.q*self.S0*np.exp(-self.q*self.T)*norm.cdf(-d1)) / 365
        
        if option_type == 'call':
            rho = self.K*self.T*np.exp(-self.r*self.T)*norm.cdf(d2) / 100
        else:
            rho = -self.K*self.T*np.exp(-self.r*self.T)*norm.cdf(-d2) / 100
        
        return {'Price': price, 'Delta': delta, 'Gamma': gamma, 'Vega': vega, 'Theta': theta, 'Rho': rho}
    
    def heston_model_simulation(self, n_sims=10000, n_steps=252, kappa=2, theta=0.04, 
                                xi=0.3, rho=-0.7, v0=None):
        """Heston stochastic volatility model simulation"""
        if v0 is None:
            v0 = self.sigma**2
            
        dt = self.T / n_steps
        sqrt_dt = np.sqrt(dt)
        
        S = np.zeros((n_steps + 1, n_sims))
        v = np.zeros((n_steps + 1, n_sims))
        S[0] = self.S0
        v[0] = v0
        
        for t in range(1, n_steps + 1):
            Z1 = np.random.standard_normal(n_sims)
            Z2 = rho * Z1 + np.sqrt(1 - rho**2) * np.random.standard_normal(n_sims)
            
            v[t] = np.maximum(v[t-1] + kappa*(theta - v[t-1])*dt + xi*np.sqrt(v[t-1])*sqrt_dt*Z2, 0)
            S[t] = S[t-1] * np.exp((self.r - self.q - 0.5*v[t-1])*dt + np.sqrt(v[t-1])*sqrt_dt*Z1)
        
        return S, v
    
    def merton_jump_diffusion(self, n_sims=10000, n_steps=252, lambda_jump=0.1, 
                             mu_jump=-0.02, sigma_jump=0.05):
        """Merton jump-diffusion model"""
        dt = self.T / n_steps
        sqrt_dt = np.sqrt(dt)
        
        S = np.zeros((n_steps + 1, n_sims))
        S[0] = self.S0
        
        for t in range(1, n_steps + 1):
            Z = np.random.standard_normal(n_sims)
            N_jumps = np.random.poisson(lambda_jump * dt, n_sims)
            J = np.random.normal(mu_jump, sigma_jump, n_sims) * N_jumps
            
            S[t] = S[t-1] * np.exp((self.r - self.q - 0.5*self.sigma**2)*dt 
                                   + self.sigma*sqrt_dt*Z + J)
        
        return S
    
    def asian_option_pricing(self, n_sims=10000, n_steps=252, option_type='call'):
        """Price Asian (average price) options using Monte Carlo"""
        S, _ = self.heston_model_simulation(n_sims, n_steps)
        avg_prices = np.mean(S, axis=0)
        
        if option_type == 'call':
            payoffs = np.maximum(avg_prices - self.K, 0)
        else:
            payoffs = np.maximum(self.K - avg_prices, 0)
        
        price = np.exp(-self.r*self.T) * np.mean(payoffs)
        std_error = np.std(payoffs) / np.sqrt(n_sims) * np.exp(-self.r*self.T)
        
        return price, std_error
    
    def barrier_option_pricing(self, barrier, barrier_type='up-and-out', 
                               option_type='call', n_sims=10000, n_steps=252):
        """Price barrier options with path monitoring"""
        S, _ = self.heston_model_simulation(n_sims, n_steps)
        
        if barrier_type == 'up-and-out':
            knocked_out = np.any(S > barrier, axis=0)
        elif barrier_type == 'down-and-out':
            knocked_out = np.any(S < barrier, axis=0)
        elif barrier_type == 'up-and-in':
            knocked_out = ~np.any(S > barrier, axis=0)
        else:
            knocked_out = ~np.any(S < barrier, axis=0)
        
        final_prices = S[-1]
        if option_type == 'call':
            payoffs = np.maximum(final_prices - self.K, 0)
        else:
            payoffs = np.maximum(self.K - final_prices, 0)
        
        payoffs[knocked_out] = 0
        price = np.exp(-self.r*self.T) * np.mean(payoffs)
        
        return price

class PortfolioRiskAnalytics:
    """Advanced portfolio risk management and VaR calculations"""
    
    def __init__(self, returns, weights=None):
        self.returns = returns
        self.weights = weights if weights is not None else np.ones(len(returns.columns))/len(returns.columns)
        self.portfolio_returns = (returns * self.weights).sum(axis=1)
    
    def calculate_var_cvar(self, confidence_level=0.95):
        """Calculate Value at Risk and Conditional Value at Risk"""
        var = np.percentile(self.portfolio_returns, (1-confidence_level)*100)
        cvar = self.portfolio_returns[self.portfolio_returns <= var].mean()
        
        return {'VaR': -var, 'CVaR': -cvar}
    
    def calculate_sharpe_sortino(self, rf_rate=0.02):
        """Calculate Sharpe and Sortino ratios"""
        excess_returns = self.portfolio_returns - rf_rate/252
        sharpe = np.sqrt(252) * excess_returns.mean() / self.portfolio_returns.std()
        
        downside_returns = self.portfolio_returns[self.portfolio_returns < 0]
        sortino = np.sqrt(252) * excess_returns.mean() / downside_returns.std()
        
        return {'Sharpe': sharpe, 'Sortino': sortino}

# Streamlit App
def main():
    st.markdown('<h1 class="main-header">📈 Advanced Quantitative Finance Engine</h1>', unsafe_allow_html=True)
    st.markdown("### Monte Carlo Simulations | Options Pricing | Portfolio Risk Management")
    
    # Sidebar for inputs
    st.sidebar.title("⚙️ Configuration")
    
    analysis_type = st.sidebar.selectbox(
        "Select Analysis Type",
        ["Black-Scholes & Greeks", "Monte Carlo Simulations", "Exotic Options", "Portfolio Risk Analytics"]
    )
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Market Parameters")
    
    S0 = st.sidebar.number_input("Current Stock Price (S₀)", value=100.0, min_value=1.0, step=1.0)
    K = st.sidebar.number_input("Strike Price (K)", value=105.0, min_value=1.0, step=1.0)
    T = st.sidebar.slider("Time to Maturity (Years)", 0.1, 5.0, 1.0, 0.1)
    r = st.sidebar.slider("Risk-Free Rate (%)", 0.0, 20.0, 5.0, 0.1) / 100
    sigma = st.sidebar.slider("Volatility (%)", 5.0, 100.0, 25.0, 1.0) / 100
    q = st.sidebar.slider("Dividend Yield (%)", 0.0, 10.0, 0.0, 0.1) / 100
    
    engine = AdvancedOptionsEngine(S0, K, T, r, sigma, q)
    
    if analysis_type == "Black-Scholes & Greeks":
        show_black_scholes_analysis(engine)
    elif analysis_type == "Monte Carlo Simulations":
        show_monte_carlo_simulations(engine)
    elif analysis_type == "Exotic Options":
        show_exotic_options(engine)
    else:
        show_portfolio_analytics()

def show_black_scholes_analysis(engine):
    st.header("🎯 Black-Scholes Pricing & Greeks")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📞 Call Option")
        greeks_call = engine.calculate_greeks('call')
        
        st.metric("Option Price", f"${greeks_call['Price']:.4f}")
        
        greek_cols = st.columns(3)
        greek_cols[0].metric("Delta (Δ)", f"{greeks_call['Delta']:.4f}")
        greek_cols[1].metric("Gamma (Γ)", f"{greeks_call['Gamma']:.6f}")
        greek_cols[2].metric("Vega (ν)", f"{greeks_call['Vega']:.4f}")
        
        greek_cols2 = st.columns(2)
        greek_cols2[0].metric("Theta (Θ)", f"{greeks_call['Theta']:.4f}")
        greek_cols2[1].metric("Rho (ρ)", f"{greeks_call['Rho']:.4f}")
    
    with col2:
        st.subheader("📉 Put Option")
        greeks_put = engine.calculate_greeks('put')
        
        st.metric("Option Price", f"${greeks_put['Price']:.4f}")
        
        greek_cols = st.columns(3)
        greek_cols[0].metric("Delta (Δ)", f"{greeks_put['Delta']:.4f}")
        greek_cols[1].metric("Gamma (Γ)", f"{greeks_put['Gamma']:.6f}")
        greek_cols[2].metric("Vega (ν)", f"{greeks_put['Vega']:.4f}")
        
        greek_cols2 = st.columns(2)
        greek_cols2[0].metric("Theta (Θ)", f"{greeks_put['Theta']:.4f}")
        greek_cols2[1].metric("Rho (ρ)", f"{greeks_put['Rho']:.4f}")
    
    # Greeks surface visualization
    st.subheader("📊 Greeks Visualization")
    
    spot_prices = np.linspace(engine.S0 * 0.7, engine.S0 * 1.3, 50)
    deltas = []
    gammas = []
    vegas = []
    
    for S in spot_prices:
        temp_engine = AdvancedOptionsEngine(S, engine.K, engine.T, engine.r, engine.sigma)
        greeks = temp_engine.calculate_greeks('call')
        deltas.append(greeks['Delta'])
        gammas.append(greeks['Gamma'])
        vegas.append(greeks['Vega'])
    
    fig = make_subplots(rows=1, cols=3, subplot_titles=("Delta", "Gamma", "Vega"))
    
    fig.add_trace(go.Scatter(x=spot_prices, y=deltas, name="Delta", line=dict(color='blue', width=3)), row=1, col=1)
    fig.add_trace(go.Scatter(x=spot_prices, y=gammas, name="Gamma", line=dict(color='red', width=3)), row=1, col=2)
    fig.add_trace(go.Scatter(x=spot_prices, y=vegas, name="Vega", line=dict(color='green', width=3)), row=1, col=3)
    
    fig.update_xaxes(title_text="Spot Price", row=1, col=1)
    fig.update_xaxes(title_text="Spot Price", row=1, col=2)
    fig.update_xaxes(title_text="Spot Price", row=1, col=3)
    
    fig.update_layout(height=400, showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

def show_monte_carlo_simulations(engine):
    st.header("🎲 Monte Carlo Simulations")
    
    col1, col2 = st.columns(2)
    
    n_sims = col1.selectbox("Number of Simulations", [1000, 5000, 10000, 50000], index=2)
    model_type = col2.selectbox("Model Type", ["Heston Stochastic Volatility", "Jump-Diffusion"])
    
    with st.spinner("Running Monte Carlo simulations..."):
        if model_type == "Heston Stochastic Volatility":
            S, v = engine.heston_model_simulation(n_sims=n_sims)
            
            col1, col2, col3 = st.columns(3)
            
            call_payoffs = np.maximum(S[-1] - engine.K, 0)
            call_price = np.exp(-engine.r*engine.T) * np.mean(call_payoffs)
            
            col1.metric("Call Option Price", f"${call_price:.4f}")
            col2.metric("Avg Terminal Price", f"${np.mean(S[-1]):.2f}")
            col3.metric("Avg Terminal Vol", f"{np.sqrt(np.mean(v[-1]))*100:.2f}%")
            
            # Plot simulations
            fig = make_subplots(rows=1, cols=2, subplot_titles=("Price Paths (Sample)", "Volatility Paths (Sample)"))
            
            sample_paths = min(100, n_sims)
            for i in range(sample_paths):
                fig.add_trace(go.Scatter(y=S[:, i], mode='lines', line=dict(width=0.5), 
                                        showlegend=False, opacity=0.3), row=1, col=1)
                fig.add_trace(go.Scatter(y=np.sqrt(v[:, i]), mode='lines', line=dict(width=0.5), 
                                        showlegend=False, opacity=0.3), row=1, col=2)
            
            fig.update_xaxes(title_text="Time Steps", row=1, col=1)
            fig.update_xaxes(title_text="Time Steps", row=1, col=2)
            fig.update_yaxes(title_text="Stock Price", row=1, col=1)
            fig.update_yaxes(title_text="Volatility", row=1, col=2)
            
            fig.update_layout(height=500)
            st.plotly_chart(fig, use_container_width=True)
            
        else:
            S = engine.merton_jump_diffusion(n_sims=n_sims)
            
            call_payoffs = np.maximum(S[-1] - engine.K, 0)
            call_price = np.exp(-engine.r*engine.T) * np.mean(call_payoffs)
            
            col1, col2 = st.columns(2)
            col1.metric("Call Option Price", f"${call_price:.4f}")
            col2.metric("Avg Terminal Price", f"${np.mean(S[-1]):.2f}")
            
            # Plot jump paths
            fig = go.Figure()
            sample_paths = min(100, n_sims)
            for i in range(sample_paths):
                fig.add_trace(go.Scatter(y=S[:, i], mode='lines', line=dict(width=0.5), 
                                        showlegend=False, opacity=0.3))
            
            fig.update_layout(title="Jump-Diffusion Price Paths (Sample)", 
                            xaxis_title="Time Steps", yaxis_title="Stock Price", height=500)
            st.plotly_chart(fig, use_container_width=True)
        
        # Terminal distribution
        st.subheader("📊 Terminal Price Distribution")
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=S[-1], nbinsx=50, name="Terminal Prices"))
        fig.add_vline(x=engine.K, line_dash="dash", line_color="red", 
                     annotation_text=f"Strike: ${engine.K}")
        fig.update_layout(xaxis_title="Terminal Stock Price", yaxis_title="Frequency", height=400)
        st.plotly_chart(fig, use_container_width=True)

def show_exotic_options(engine):
    st.header("🌟 Exotic Options Pricing")
    
    exotic_type = st.selectbox("Select Exotic Option", ["Asian Option", "Barrier Option"])
    
    if exotic_type == "Asian Option":
        st.subheader("📈 Asian (Average Price) Option")
        
        option_type = st.radio("Option Type", ["call", "put"], horizontal=True)
        n_sims = st.slider("Number of Simulations", 1000, 50000, 10000, 1000)
        
        if st.button("Calculate Price", type="primary"):
            with st.spinner("Pricing Asian option..."):
                price, std_error = engine.asian_option_pricing(n_sims=n_sims, option_type=option_type)
                
                col1, col2, col3 = st.columns(3)
                col1.metric("Asian Option Price", f"${price:.4f}")
                col2.metric("Standard Error", f"${std_error:.4f}")
                col3.metric("95% Confidence Interval", f"±${1.96*std_error:.4f}")
                
                st.success("✅ Calculation Complete!")
    
    else:
        st.subheader("🚧 Barrier Option")
        
        col1, col2 = st.columns(2)
        barrier = col1.number_input("Barrier Level", value=110.0, min_value=1.0)
        barrier_type = col2.selectbox("Barrier Type", ["up-and-out", "down-and-out", "up-and-in", "down-and-in"])
        
        option_type = st.radio("Option Type", ["call", "put"], horizontal=True)
        n_sims = st.slider("Number of Simulations", 1000, 50000, 10000, 1000)
        
        if st.button("Calculate Price", type="primary"):
            with st.spinner("Pricing barrier option..."):
                price = engine.barrier_option_pricing(barrier, barrier_type, option_type, n_sims=n_sims)
                
                st.metric("Barrier Option Price", f"${price:.4f}")
                st.success("✅ Calculation Complete!")

def show_portfolio_analytics():
    st.header("📊 Portfolio Risk Analytics")
    
    st.markdown("### Generate Synthetic Portfolio Returns")
    
    col1, col2, col3 = st.columns(3)
    n_assets = col1.number_input("Number of Assets", 2, 10, 3)
    n_days = col2.number_input("Historical Days", 100, 2000, 1000)
    seed = col3.number_input("Random Seed", 0, 1000, 42)
    
    if st.button("Generate Portfolio", type="primary"):
        np.random.seed(seed)
        
        # Generate correlated returns
        dates = pd.date_range(end=datetime.now(), periods=n_days, freq='D')
        returns_data = {}
        
        for i in range(n_assets):
            mu = np.random.uniform(0.0001, 0.0005)
            sig = np.random.uniform(0.01, 0.03)
            returns_data[f'Asset_{i+1}'] = np.random.normal(mu, sig, n_days)
        
        returns_df = pd.DataFrame(returns_data, index=dates)
        
        portfolio = PortfolioRiskAnalytics(returns_df)
        
        # Display metrics
        st.subheader("📈 Portfolio Performance Metrics")
        
        risk_metrics = portfolio.calculate_var_cvar(confidence_level=0.95)
        perf_metrics = portfolio.calculate_sharpe_sortino()
        
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("95% VaR", f"{risk_metrics['VaR']*100:.4f}%")
        col2.metric("95% CVaR", f"{risk_metrics['CVaR']*100:.4f}%")
        col3.metric("Sharpe Ratio", f"{perf_metrics['Sharpe']:.4f}")
        col4.metric("Sortino Ratio", f"{perf_metrics['Sortino']:.4f}")
        
        # Visualizations
        col1, col2 = st.columns(2)
        
        with col1:
            # Cumulative returns
            cumulative_returns = (1 + portfolio.portfolio_returns).cumprod()
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=cumulative_returns.index, y=cumulative_returns.values, 
                                    mode='lines', name='Portfolio', line=dict(width=2)))
            fig.update_layout(title="Cumulative Returns", xaxis_title="Date", 
                            yaxis_title="Cumulative Return", height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Returns distribution with VaR
            var_95 = np.percentile(portfolio.portfolio_returns, 5)
            fig = go.Figure()
            fig.add_trace(go.Histogram(x=portfolio.portfolio_returns, nbinsx=50, name="Returns"))
            fig.add_vline(x=var_95, line_dash="dash", line_color="red", 
                         annotation_text=f"95% VaR: {var_95:.4f}")
            fig.update_layout(title="Returns Distribution", xaxis_title="Daily Returns", 
                            yaxis_title="Frequency", height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        # Correlation heatmap
        st.subheader("🔥 Asset Correlation Matrix")
        corr_matrix = returns_df.corr()
        
        fig = go.Figure(data=go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns,
            y=corr_matrix.columns,
            colorscale='RdBu',
            zmid=0
        ))
        fig.update_layout(title="Correlation Heatmap", height=500)
        st.plotly_chart(fig, use_container_width=True)

if __name__ == "__main__":
    main()
