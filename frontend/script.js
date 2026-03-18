// Configuration
const API_BASE_URL = 'http://localhost:5000/api';

// Global variables
let metricsChart = null;
let allMetrics = {};
let selectedModel = 'random_forest';

const metricNames = ['accuracy', 'precision', 'recall', 'f1_score', 'auc_roc'];
const metricLabels = {
    accuracy: 'Accuracy',
    precision: 'Precision',
    recall: 'Recall',
    f1_score: 'F1-Score',
    auc_roc: 'AUC-ROC'
};

// Initialize on page load
document.addEventListener('DOMContentLoaded', function() {
    console.log('🚀 API Abuse Risk Scoring System Initialized');

    const modelSelect = document.getElementById('modelSelect');
    selectedModel = modelSelect.value;
    modelSelect.addEventListener('change', handleModelChange);
    
    // Load initial data
    loadStatistics();
    loadMetrics();
    checkSystemHealth();
    
    // Setup form submission
    document.getElementById('predictionForm').addEventListener('submit', handlePrediction);
    
    // Setup auto-refresh
    setInterval(checkSystemHealth, 30000); // Every 30 seconds
});

// Check system health
async function checkSystemHealth() {
    try {
        const response = await fetch(`${API_BASE_URL}/health`);
        const data = await response.json();
        
        const statusBadge = document.getElementById('systemStatus');
        if (data.status === 'healthy') {
            statusBadge.innerHTML = '<span class="status-dot"></span><span>System Active</span>';
            statusBadge.style.background = 'var(--success-color)';
        } else {
            statusBadge.innerHTML = '<span class="status-dot"></span><span>System Error</span>';
            statusBadge.style.background = 'var(--danger-color)';
        }
    } catch (error) {
        console.error('Health check failed:', error);
        const statusBadge = document.getElementById('systemStatus');
        statusBadge.innerHTML = '<span class="status-dot"></span><span>Server Offline</span>';
        statusBadge.style.background = 'var(--danger-color)';
    }
}

// Load statistics
async function loadStatistics() {
    try {
        const response = await fetch(`${API_BASE_URL}/statistics`);
        const data = await response.json();
        
        // Animate numbers
        animateValue('totalRequests', 0, data.total_requests, 1000);
        animateValue('abuseCount', 0, data.abuse_cases, 1000);
        animateValue('normalCount', 0, data.normal_cases, 1000);
    } catch (error) {
        console.error('Failed to load statistics:', error);
        document.getElementById('totalRequests').textContent = '-';
        document.getElementById('abuseCount').textContent = '-';
        document.getElementById('normalCount').textContent = '-';
    }
}

// Animate number counting
function animateValue(id, start, end, duration) {
    const element = document.getElementById(id);
    const range = end - start;
    const increment = range / (duration / 16);
    let current = start;
    
    const timer = setInterval(() => {
        current += increment;
        if ((increment > 0 && current >= end) || (increment < 0 && current <= end)) {
            current = end;
            clearInterval(timer);
        }
        element.textContent = formatNumber(Math.floor(current));
    }, 16);
}

// Load model metrics
async function loadMetrics() {
    try {
        const response = await fetch(`${API_BASE_URL}/metrics`);
        const data = await response.json();

        allMetrics = data.metrics || {};
        updateMetricsView(selectedModel);
    } catch (error) {
        console.error('Failed to load metrics:', error);
        showToast('Failed to load model metrics', 'error');
    }
}

function handleModelChange(event) {
    selectedModel = event.target.value;
    updateMetricsView(selectedModel);
}

function updateMetricsView(modelName) {
    if (!allMetrics || Object.keys(allMetrics).length === 0) {
        return;
    }

    const availableModels = Object.keys(allMetrics);
    const resolvedModel = allMetrics[modelName] ? modelName : availableModels[0];
    selectedModel = resolvedModel;

    const modelSelect = document.getElementById('modelSelect');
    if (modelSelect && modelSelect.value !== resolvedModel) {
        modelSelect.value = resolvedModel;
    }

    displayMetrics(allMetrics, resolvedModel);
    updateAccuracy(resolvedModel);
    updateSelectedMetricsModel(resolvedModel);
    createMetricsChart(allMetrics, resolvedModel);
}

function updateSelectedMetricsModel(modelName) {
    const label = formatModelName(modelName);
    document.getElementById('selectedMetricsModel').textContent = label;
}

function updateAccuracy(modelName) {
    const accuracy = allMetrics?.[modelName]?.accuracy;
    document.getElementById('accuracy').textContent =
        accuracy !== undefined ? `${(accuracy * 100).toFixed(2)}%` : '-';
}

// Display metrics
function displayMetrics(metrics, modelName) {
    const metricsGrid = document.getElementById('metricsGrid');
    metricsGrid.innerHTML = '';

    const modelMetrics = metrics[modelName];
    if (!modelMetrics) {
        return;
    }

    metricNames.forEach(metric => {
        const metricItem = document.createElement('div');
        metricItem.className = 'metric-item';
        metricItem.innerHTML = `
            <span class="metric-label">${metricLabels[metric]}</span>
            <span class="metric-value">${(modelMetrics[metric] * 100).toFixed(2)}%</span>
        `;
        metricsGrid.appendChild(metricItem);
    });
}

// Create metrics chart
function createMetricsChart(metrics, highlightedModel) {
    const ctx = document.getElementById('metricsChart').getContext('2d');

    // Prepare data
    const models = Object.keys(metrics);
    const datasets = [
        {
            label: 'Accuracy',
            data: models.map(m => (metrics[m].accuracy * 100).toFixed(2)),
            backgroundColor: models.map(m => m === highlightedModel ? 'rgba(37, 99, 235, 0.8)' : 'rgba(37, 99, 235, 0.25)'),
        },
        {
            label: 'Precision',
            data: models.map(m => (metrics[m].precision * 100).toFixed(2)),
            backgroundColor: models.map(m => m === highlightedModel ? 'rgba(16, 185, 129, 0.8)' : 'rgba(16, 185, 129, 0.25)'),
        },
        {
            label: 'Recall',
            data: models.map(m => (metrics[m].recall * 100).toFixed(2)),
            backgroundColor: models.map(m => m === highlightedModel ? 'rgba(245, 158, 11, 0.8)' : 'rgba(245, 158, 11, 0.25)'),
        },
        {
            label: 'F1-Score',
            data: models.map(m => (metrics[m].f1_score * 100).toFixed(2)),
            backgroundColor: models.map(m => m === highlightedModel ? 'rgba(239, 68, 68, 0.8)' : 'rgba(239, 68, 68, 0.25)'),
        }
    ];
    
    // Destroy existing chart if it exists
    if (metricsChart) {
        metricsChart.destroy();
    }
    
    // Create new chart
    metricsChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: models.map(m => m.replace('_', ' ').toUpperCase()),
            datasets: datasets
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                title: {
                    display: true,
                    text: `Holdout Model Performance Comparison (${formatModelName(highlightedModel)} highlighted)`,
                    font: {
                        size: 16,
                        weight: 'bold'
                    }
                },
                legend: {
                    position: 'top',
                }
            },
            scales: {
                y: {
                    beginAtZero: true,
                    max: 100,
                    ticks: {
                        callback: function(value) {
                            return value + '%';
                        }
                    }
                }
            }
        }
    });
}

// Handle prediction form submission
async function handlePrediction(event) {
    event.preventDefault();
    
    const form = event.target;
    const submitBtn = form.querySelector('button[type="submit"]');
    const btnText = submitBtn.querySelector('.btn-text');
    const btnLoader = submitBtn.querySelector('.btn-loader');
    
    // Disable form
    submitBtn.disabled = true;
    btnText.style.display = 'none';
    btnLoader.style.display = 'inline';
    
    // Get form data
    const formData = {
        ip_address: form.ip_address.value,
        endpoint: form.endpoint.value,
        method: form.method.value,
        status_code: parseInt(form.status_code.value),
        response_time: parseFloat(form.response_time.value),
        payload_size: parseFloat(form.payload_size.value),
        user_agent: form.user_agent.value || 'unknown',
        model: form.model.value
    };
    
    try {
        const response = await fetch(`${API_BASE_URL}/predict`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(formData)
        });
        
        if (!response.ok) {
            throw new Error('Prediction failed');
        }
        
        const result = await response.json();
        displayRiskResult(result);
        updateMetricsView(result.model_used);
        showToast('Risk assessment completed successfully', 'success');
        
    } catch (error) {
        console.error('Prediction error:', error);
        showToast('Failed to perform risk assessment. Please check if the server is running.', 'error');
    } finally {
        // Re-enable form
        submitBtn.disabled = false;
        btnText.style.display = 'inline';
        btnLoader.style.display = 'none';
    }
}

// Display risk result
function displayRiskResult(result) {
    const resultDiv = document.getElementById('riskResult');
    const riskScore = result.risk_score;
    const riskLevel = result.risk_level;
    
    // Show result
    resultDiv.style.display = 'block';
    resultDiv.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    
    // Update risk score circle
    updateRiskScoreCircle(riskScore);
    
    // Update risk level badge
    const riskLevelBadge = document.getElementById('riskLevelBadge');
    riskLevelBadge.textContent = riskLevel;
    riskLevelBadge.className = 'risk-level-badge ' + riskLevel.toLowerCase();
    
    // Update details
    document.getElementById('riskScoreNumber').textContent = riskScore;
    document.getElementById('predictionValue').textContent = result.is_abuse ? '⚠️ Potential Abuse' : '✅ Normal Request';
    document.getElementById('confidenceValue').textContent = (result.probability * 100).toFixed(2) + '%';
    document.getElementById('modelUsedValue').textContent = result.model_used.replace('_', ' ').toUpperCase();
    
    // Update interpretation
    const interpretationText = document.getElementById('interpretationText');
    interpretationText.textContent = getInterpretation(riskScore, result.is_abuse);
}

// Update risk score circle
function updateRiskScoreCircle(score) {
    const circle = document.getElementById('riskProgressCircle');
    const circumference = 565.48;
    const offset = circumference - (score / 100) * circumference;
    
    circle.style.strokeDashoffset = offset;
    
    // Update color based on risk level
    if (score <= 30) {
        circle.style.stroke = 'var(--success-color)';
    } else if (score <= 60) {
        circle.style.stroke = 'var(--warning-color)';
    } else {
        circle.style.stroke = 'var(--danger-color)';
    }
}

// Get risk interpretation
function getInterpretation(score, isAbuse) {
    if (score <= 30) {
        return 'This request shows normal behavior patterns with low risk indicators. No immediate action required, but continue monitoring as part of regular security practices.';
    } else if (score <= 60) {
        return 'This request exhibits some unusual characteristics that warrant attention. Consider implementing rate limiting, additional logging, or manual review of similar patterns.';
    } else {
        return 'This request displays high-risk characteristics consistent with potential abuse. Immediate investigation recommended. Consider blocking or throttling similar requests and reviewing security policies.';
    }
}

// Fill sample data
function fillSampleData() {
    const form = document.getElementById('predictionForm');
    
    const samples = [
        {
            ip_address: '192.168.1.100',
            endpoint: '/api/users',
            method: 'GET',
            status_code: 200,
            response_time: 150,
            payload_size: 1024,
            user_agent: 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        },
        {
            ip_address: '10.0.0.5',
            endpoint: '/api/admin/delete',
            method: 'DELETE',
            status_code: 403,
            response_time: 50,
            payload_size: 0,
            user_agent: 'curl/7.68.0'
        },
        {
            ip_address: '172.16.0.50',
            endpoint: '/api/data?q=test',
            method: 'POST',
            status_code: 500,
            response_time: 3000,
            payload_size: 50000,
            user_agent: 'bot-crawler/1.0'
        }
    ];
    
    // Select random sample
    const sample = samples[Math.floor(Math.random() * samples.length)];
    
    form.ip_address.value = sample.ip_address;
    form.endpoint.value = sample.endpoint;
    form.method.value = sample.method;
    form.status_code.value = sample.status_code;
    form.response_time.value = sample.response_time;
    form.payload_size.value = sample.payload_size;
    form.user_agent.value = sample.user_agent;
    
    showToast('Sample data loaded', 'success');
}

// Show toast notification
function showToast(message, type = 'success') {
    const toast = document.getElementById('toast');
    toast.textContent = message;
    toast.className = `toast ${type} show`;
    
    setTimeout(() => {
        toast.className = 'toast';
    }, 3000);
}

// Format number
function formatNumber(num) {
    if (num >= 1000000) {
        return (num / 1000000).toFixed(1) + 'M';
    } else if (num >= 1000) {
        return (num / 1000).toFixed(1) + 'K';
    }
    return num.toString();
}

function formatModelName(modelName) {
    return modelName
        .split('_')
        .map(part => part.charAt(0).toUpperCase() + part.slice(1))
        .join(' ');
}

// Utility function to generate random test data
function generateRandomRequest() {
    const ips = ['192.168.1.', '10.0.0.', '172.16.0.', '203.0.113.'];
    const endpoints = ['/api/users', '/api/data', '/api/auth', '/api/posts', '/api/admin'];
    const methods = ['GET', 'POST', 'PUT', 'DELETE'];
    const statusCodes = [200, 201, 400, 401, 403, 404, 500, 503];
    
    return {
        ip_address: ips[Math.floor(Math.random() * ips.length)] + Math.floor(Math.random() * 255),
        endpoint: endpoints[Math.floor(Math.random() * endpoints.length)],
        method: methods[Math.floor(Math.random() * methods.length)],
        status_code: statusCodes[Math.floor(Math.random() * statusCodes.length)],
        response_time: Math.floor(Math.random() * 1000),
        payload_size: Math.floor(Math.random() * 10000),
        user_agent: 'Mozilla/5.0 (Generated Test)'
    };
}

console.log('✅ Script loaded successfully');
