/**
 * Chart.js utilities for Network Anomaly Detection Dashboard
 */

// Common chart options
const commonOptions = {
    responsive: true,
    maintainAspectRatio: false,
    plugins: {
        legend: {
            position: 'bottom',
            labels: {
                font: { size: 12 }
            }
        }
    }
};

// Color schemes
const colors = {
    primary: '#667eea',
    secondary: '#764ba2',
    success: '#48bb78',
    danger: '#f56565',
    warning: '#ed8936',
    info: '#4299e1',
    dark: '#2d3748',
    light: '#f7fafc'
};

const chartColors = {
    tcp: '#36a2eb',
    udp: '#ffce56',
    icmp: '#4bc0c0',
    anomalies: '#ff6384',
    normal: '#36a2eb'
};

/**
 * Create a line chart
 */
function createLineChart(ctx, labels, datasets, title = null) {
    return new Chart(ctx, {
        type: 'line',
        data: { labels, datasets },
        options: {
            ...commonOptions,
            plugins: {
                ...commonOptions.plugins,
                title: title ? { display: true, text: title } : {}
            }
        }
    });
}

/**
 * Create a bar chart
 */
function createBarChart(ctx, labels, datasets, title = null) {
    return new Chart(ctx, {
        type: 'bar',
        data: { labels, datasets },
        options: {
            ...commonOptions,
            plugins: {
                ...commonOptions.plugins,
                title: title ? { display: true, text: title } : {}
            },
            scales: { y: { beginAtZero: true } }
        }
    });
}

/**
 * Create a pie/doughnut chart
 */
function createPieChart(ctx, labels, data, type = 'doughnut') {
    return new Chart(ctx, {
        type: type,
        data: { labels, datasets: [{ data, backgroundColor: Object.values(chartColors) }] },
        options: commonOptions
    });
}

/**
 * Format timestamp for display
 */
function formatTimestamp(timestamp) {
    const date = new Date(timestamp);
    return date.toLocaleString();
}

/**
 * Update chart with new data
 */
function updateChart(chart, newData) {
    chart.data.datasets.forEach((dataset, index) => {
        dataset.data = newData[index];
    });
    chart.update();
}

/**
 * Export chart as image
 */
function exportChartAsImage(chartId, filename = 'chart.png') {
    const canvas = document.getElementById(chartId);
    if (canvas) {
        const link = document.createElement('a');
        link.download = filename;
        link.href = canvas.toDataURL();
        link.click();
    }
}