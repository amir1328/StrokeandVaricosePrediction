// Main JavaScript for ML Health Predictor

// Global variables
let isLoading = false;

// Initialize when DOM is loaded
document.addEventListener('DOMContentLoaded', function() {
    initializeApp();
});

function initializeApp() {
    // Add smooth scrolling to all anchor links
    addSmoothScrolling();
    
    // Initialize tooltips if Bootstrap is available
    if (typeof bootstrap !== 'undefined') {
        initializeTooltips();
    }
    
    // Add loading states to forms
    initializeFormLoading();
    
    // Add animation classes to elements as they come into view
    initializeScrollAnimations();
    
    // Initialize health check
    checkAppHealth();
}

function addSmoothScrolling() {
    document.querySelectorAll('a[href^="#"]').forEach(anchor => {
        anchor.addEventListener('click', function (e) {
            e.preventDefault();
            const target = document.querySelector(this.getAttribute('href'));
            if (target) {
                target.scrollIntoView({
                    behavior: 'smooth',
                    block: 'start'
                });
            }
        });
    });
}

function initializeTooltips() {
    const tooltipTriggerList = [].slice.call(document.querySelectorAll('[data-bs-toggle="tooltip"]'));
    tooltipTriggerList.map(function (tooltipTriggerEl) {
        return new bootstrap.Tooltip(tooltipTriggerEl);
    });
}

function initializeFormLoading() {
    const forms = document.querySelectorAll('form');
    forms.forEach(form => {
        form.addEventListener('submit', function() {
            const submitBtn = form.querySelector('button[type="submit"]');
            if (submitBtn && !isLoading) {
                addLoadingState(submitBtn);
            }
        });
    });
}

function addLoadingState(button) {
    if (!button) return;
    
    isLoading = true;
    const originalText = button.innerHTML;
    const loadingText = '<i class="fas fa-spinner fa-spin me-2"></i>Processing...';
    
    button.innerHTML = loadingText;
    button.disabled = true;
    button.classList.add('loading');
    
    // Store original text for restoration
    button.dataset.originalText = originalText;
}

function removeLoadingState(button) {
    if (!button) return;
    
    isLoading = false;
    const originalText = button.dataset.originalText || button.innerHTML;
    
    button.innerHTML = originalText;
    button.disabled = false;
    button.classList.remove('loading');
}

function initializeScrollAnimations() {
    const observerOptions = {
        threshold: 0.1,
        rootMargin: '0px 0px -50px 0px'
    };
    
    const observer = new IntersectionObserver((entries) => {
        entries.forEach(entry => {
            if (entry.isIntersecting) {
                entry.target.classList.add('fade-in-up');
                observer.unobserve(entry.target);
            }
        });
    }, observerOptions);
    
    // Observe elements that should animate
    const animatedElements = document.querySelectorAll('.card, .feature-card, .stat-item');
    animatedElements.forEach(el => {
        observer.observe(el);
    });
}

async function checkAppHealth() {
    try {
        const response = await fetch('/api/health');
        const health = await response.json();
        
        if (health.status === 'healthy') {
            console.log('✅ App is healthy');
            updateHealthStatus(health);
        } else {
            console.warn('⚠️ App health check failed');
        }
    } catch (error) {
        console.error('❌ Health check error:', error);
    }
}

function updateHealthStatus(health) {
    // Update UI elements based on health status
    const strokeStatus = document.getElementById('strokeModelStatus');
    const varicoseStatus = document.getElementById('varicoseModelStatus');
    
    if (strokeStatus) {
        strokeStatus.innerHTML = health.stroke_model_loaded ? 
            '<i class="fas fa-check-circle text-success me-1"></i>Ready' :
            '<i class="fas fa-exclamation-triangle text-warning me-1"></i>Not Loaded';
    }
    
    if (varicoseStatus) {
        varicoseStatus.innerHTML = health.varicose_model_loaded ? 
            '<i class="fas fa-check-circle text-success me-1"></i>Ready' :
            '<i class="fas fa-clock text-info me-1"></i>In Development';
    }
}

// Utility Functions
function showNotification(message, type = 'info', duration = 5000) {
    const notification = document.createElement('div');
    notification.className = `alert alert-${type} alert-dismissible fade show position-fixed`;
    notification.style.cssText = 'top: 20px; right: 20px; z-index: 9999; min-width: 300px;';
    
    notification.innerHTML = `
        ${message}
        <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
    `;
    
    document.body.appendChild(notification);
    
    // Auto remove after duration
    setTimeout(() => {
        if (notification.parentNode) {
            notification.remove();
        }
    }, duration);
}

function validateImageFile(file) {
    const validTypes = ['image/jpeg', 'image/jpg', 'image/png', 'image/webp'];
    const maxSize = 16 * 1024 * 1024; // 16MB
    
    if (!validTypes.includes(file.type)) {
        throw new Error('Please select a valid image file (JPEG, PNG, WebP)');
    }
    
    if (file.size > maxSize) {
        throw new Error('File size must be less than 16MB');
    }
    
    return true;
}

// Export functions for use in other scripts
window.MLHealthPredictor = {
    showNotification,
    validateImageFile,
    addLoadingState,
    removeLoadingState
};

console.log('🏥 ML Health Predictor - Ready!');
