// Simple refresh button handler
function addRefreshButtonHandler(buttonId) {
    var btn = document.getElementById(buttonId);
    if (btn) {
        btn.addEventListener('click', function() {
            window.location.reload(true);
        });
    }
}

document.addEventListener('DOMContentLoaded', function() {
    addRefreshButtonHandler('refresh-dashboard-btn');
    addRefreshButtonHandler('refresh-simulation-btn');
});
