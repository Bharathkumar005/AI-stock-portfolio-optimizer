import React, { useState } from 'react';
import axios from 'axios';
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from 'recharts';
import { TrendingUp, Activity, PieChart as PieChartIcon, X, Search } from 'lucide-react';
import './index.css';

function App() {
  const [tickers, setTickers] = useState(['AAPL', 'MSFT', 'TSLA', 'GOOGL']);
  const [inputValue, setInputValue] = useState('');
  const [lookbackYears, setLookbackYears] = useState(5);
  const [maxRisk, setMaxRisk] = useState('');
  const [loading, setLoading] = useState(false);
  const [results, setResults] = useState(null);
  const [error, setError] = useState(null);

  const handleAddTicker = (e) => {
    e.preventDefault();
    if (inputValue.trim() && !tickers.includes(inputValue.trim().toUpperCase())) {
      setTickers([...tickers, inputValue.trim().toUpperCase()]);
      setInputValue('');
    }
  };

  const removeTicker = (tickerToRemove) => {
    setTickers(tickers.filter(t => t !== tickerToRemove));
  };

  const handleOptimize = async () => {
    if (tickers.length === 0) return;
    
    setLoading(true);
    setError(null);
    try {
      const response = await axios.post('http://127.0.0.1:5000/api/optimize', {
        tickers: tickers,
        lookback_years: lookbackYears,
        max_risk: maxRisk
      });
      setResults(response.data);
    } catch (err) {
      console.error(err);
      setError(err.response?.data?.error || 'Failed to connect to the optimization service. Ensure backend is running.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="app-container">
      <header className="header">
        <h1>AI Portfolio Optimizer</h1>
        <p>Harness LightGBM & Random Forest to maximize your Sharpe Ratio</p>
      </header>

      <div className="glass-panel">
        <h2 className="section-title"><Search size={20} /> Select Assets</h2>
        
        <form onSubmit={handleAddTicker} className="input-container">
          <input
            type="text"
            placeholder="Enter stock ticker (e.g. NVDA)"
            value={inputValue}
            onChange={(e) => setInputValue(e.target.value)}
          />
          <button type="submit" className="primary">Add</button>
        </form>

        <div className="input-container" style={{ gap: '1rem', flexWrap: 'wrap' }}>
          <div style={{ flex: '1', minWidth: '200px' }}>
            <label style={{ display: 'block', marginBottom: '0.5rem', fontSize: '0.875rem', color: 'var(--text-secondary)' }}>Historic Lookback (Years)</label>
            <input
              type="number"
              min="1"
              max="20"
              value={lookbackYears}
              onChange={(e) => setLookbackYears(e.target.value)}
              style={{ width: '100%', padding: '0.75rem', borderRadius: '0.5rem', background: 'rgba(15, 23, 42, 0.6)', border: '1px solid var(--panel-border)', color: 'var(--text-primary)' }}
            />
          </div>
          <div style={{ flex: '1', minWidth: '200px' }}>
            <label style={{ display: 'block', marginBottom: '0.5rem', fontSize: '0.875rem', color: 'var(--text-secondary)' }}>Max Risk Limit % (Optional)</label>
            <input
              type="number"
              min="1"
              max="100"
              step="0.1"
              placeholder="e.g. 15 for 15%"
              value={maxRisk}
              onChange={(e) => setMaxRisk(e.target.value)}
              style={{ width: '100%', padding: '0.75rem', borderRadius: '0.5rem', background: 'rgba(15, 23, 42, 0.6)', border: '1px solid var(--panel-border)', color: 'var(--text-primary)' }}
            />
          </div>
        </div>

        <div className="ticker-chips">
          {tickers.map(ticker => (
            <div key={ticker} className="ticker-chip">
              {ticker}
              <button onClick={() => removeTicker(ticker)}>
                <X size={14} />
              </button>
            </div>
          ))}
        </div>

        <div style={{ marginTop: '2rem', display: 'flex', justifyContent: 'center' }}>
          <button 
            className="primary" 
            onClick={handleOptimize} 
            disabled={loading || tickers.length === 0}
            style={{ width: '100%', justifyContent: 'center', padding: '1rem', fontSize: '1.1rem' }}
          >
            {loading ? <div className="loader"></div> : <><Activity size={20} /> Build Optimal Portfolio</>}
          </button>
        </div>

        {error && (
          <div style={{ marginTop: '1rem', color: 'var(--danger)', textAlign: 'center', background: 'rgba(239, 68, 68, 0.1)', padding: '1rem', borderRadius: '0.5rem' }}>
            {error}
          </div>
        )}
      </div>

      {results && (
        <div className="dashboard-grid">
          <div className="glass-panel">
            <h2 className="section-title"><PieChartIcon size={20} /> Optimal Allocation</h2>
            <div className="stat-card">
              {Object.entries(results.weights)
                .sort(([,a], [,b]) => b - a)
                .map(([ticker, weight]) => (
                <div key={ticker} style={{ marginBottom: '1rem' }}>
                  <div className="stat-row" style={{ borderBottom: 'none', paddingBottom: 0 }}>
                    <span style={{ fontWeight: 600 }}>{ticker}</span>
                    <span>{(weight * 100).toFixed(2)}%</span>
                  </div>
                  <div className="weight-bar-bg">
                    <div 
                      className="weight-bar-fill" 
                      style={{ width: `${weight * 100}%` }}
                    ></div>
                  </div>
                </div>
              ))}
            </div>

            <h2 className="section-title" style={{ marginTop: '2rem' }}><TrendingUp size={20} /> AI Predictions</h2>
            <div className="stat-card">
              <p style={{ fontSize: '0.875rem', color: 'var(--text-secondary)', marginBottom: '1rem' }}>
                Probability of positive returns next month (LightGBM/RF Ensemble):
              </p>
              {Object.entries(results.predictions)
                .sort(([,a], [,b]) => b - a)
                .map(([ticker, prob]) => (
                <div key={ticker} className="stat-row">
                  <span>{ticker}</span>
                  <span style={{ color: prob > 0.5 ? 'var(--success)' : 'var(--text-primary)' }}>
                    {(prob * 100).toFixed(1)}%
                  </span>
                </div>
              ))}
            </div>
          </div>

          <div className="glass-panel">
            <h2 className="section-title"><Activity size={20} /> Historical Performance vs Optimized</h2>
            <p style={{ fontSize: '0.875rem', color: 'var(--text-secondary)', marginBottom: '1rem' }}>
              Normalized to 100 at the start of the 5-year period.
            </p>
            <div className="chart-container">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={results.chartData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.1)" />
                  <XAxis 
                    dataKey="date" 
                    stroke="var(--text-secondary)" 
                    tick={{ fill: 'var(--text-secondary)', fontSize: 12 }}
                    minTickGap={30}
                  />
                  <YAxis 
                    stroke="var(--text-secondary)" 
                    tick={{ fill: 'var(--text-secondary)', fontSize: 12 }}
                    domain={['auto', 'auto']}
                  />
                  <Tooltip 
                    contentStyle={{ 
                      backgroundColor: 'rgba(15, 23, 42, 0.9)', 
                      borderColor: 'var(--panel-border)',
                      borderRadius: '0.5rem',
                      color: 'white'
                    }} 
                  />
                  <Legend />
                  
                  {/* Plot individual assets faintly */}
                  {tickers.filter(t => results.weights[t] !== undefined).map((ticker, idx) => (
                    <Line 
                      key={ticker}
                      type="monotone" 
                      dataKey={ticker} 
                      stroke={`hsla(${(idx * 60) % 360}, 70%, 60%, 0.4)`} 
                      strokeWidth={1}
                      dot={false}
                    />
                  ))}

                  {/* Plot optimized portfolio prominently */}
                  <Line 
                    type="monotone" 
                    dataKey="Optimized_Portfolio" 
                    name="Optimized Portfolio"
                    stroke="url(#colorUv)" 
                    strokeWidth={3}
                    dot={false}
                    activeDot={{ r: 8 }}
                  />
                  
                  <defs>
                    <linearGradient id="colorUv" x1="0" y1="0" x2="1" y2="0">
                      <stop offset="0%" stopColor="#3b82f6" />
                      <stop offset="100%" stopColor="#8b5cf6" />
                    </linearGradient>
                  </defs>
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export default App;
