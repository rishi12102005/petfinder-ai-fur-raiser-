// Loaded before the page is drawn, so a dark-theme visitor never sees a white flash.
// A saved choice wins; otherwise the page follows the device setting.
let saved = null;
try { saved = localStorage.getItem('fur-raiser-theme'); } catch { /* storage blocked */ }
if (saved === 'dark' || (saved !== 'light' && matchMedia('(prefers-color-scheme: dark)').matches)) {
	document.documentElement.dataset.theme = 'dark';
}

// One motion switch for the whole page: CSS and scripts both read data-motion.
// The page moves unless the visitor pressed "Keep still", which saves the choice and sends 'petmove'.
function motion() {
	let paused;
	try { paused = localStorage.getItem('fur-raiser-paused') === 'yes'; } catch {}
	document.documentElement.dataset.motion = paused ? 'still' : 'on';
}
motion();
document.addEventListener('petmove', motion);
