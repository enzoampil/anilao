/**
 * Anilao Reef Monitor - Frontend Application
 */

const API_BASE = '';
let currentJobId = null;
let pollInterval = null;

// --- DOM Elements ---
const uploadArea = document.getElementById('upload-area');
const fileInput = document.getElementById('file-input');
const uploadProgress = document.getElementById('upload-progress');
const uploadProgressFill = document.getElementById('upload-progress-fill');
const uploadStatus = document.getElementById('upload-status');
const processingSection = document.getElementById('processing-section');
const processingProgressFill = document.getElementById('processing-progress-fill');
const processingStatus = document.getElementById('processing-status');
const framesProcessed = document.getElementById('frames-processed');
const framesTotal = document.getElementById('frames-total');
const resultsSection = document.getElementById('results-section');

// --- Upload Handling ---

uploadArea.addEventListener('click', () => fileInput.click());

uploadArea.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadArea.classList.add('dragover');
});

uploadArea.addEventListener('dragleave', () => {
    uploadArea.classList.remove('dragover');
});

uploadArea.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadArea.classList.remove('dragover');
    const files = e.dataTransfer.files;
    if (files.length > 0) {
        handleFileUpload(files[0]);
    }
});

fileInput.addEventListener('change', () => {
    if (fileInput.files.length > 0) {
        handleFileUpload(fileInput.files[0]);
    }
});

async function handleFileUpload(file) {
    // Validate file type
    const validTypes = ['.mov', '.mp4', '.avi', '.mkv', '.webm'];
    const ext = '.' + file.name.split('.').pop().toLowerCase();
    if (!validTypes.includes(ext)) {
        alert(`Invalid file type: ${ext}. Supported: ${validTypes.join(', ')}`);
        return;
    }

    // Show upload progress
    uploadProgress.hidden = false;
    uploadStatus.textContent = `Uploading ${file.name} (${(file.size / 1024 / 1024).toFixed(1)}MB)...`;

    const formData = new FormData();
    formData.append('file', file);

    try {
        const xhr = new XMLHttpRequest();

        xhr.upload.addEventListener('progress', (e) => {
            if (e.lengthComputable) {
                const pct = (e.loaded / e.total) * 100;
                uploadProgressFill.style.width = pct + '%';
                uploadStatus.textContent = `Uploading... ${pct.toFixed(0)}%`;
            }
        });

        const response = await new Promise((resolve, reject) => {
            xhr.onload = () => {
                if (xhr.status >= 200 && xhr.status < 300) {
                    resolve(JSON.parse(xhr.responseText));
                } else {
                    reject(new Error(xhr.responseText));
                }
            };
            xhr.onerror = () => reject(new Error('Upload failed'));
            xhr.open('POST', `${API_BASE}/api/upload`);
            xhr.send(formData);
        });

        uploadStatus.textContent = 'Upload complete! Processing started...';
        currentJobId = response.job_id;
        startPolling(currentJobId);
    } catch (err) {
        uploadStatus.textContent = `Upload failed: ${err.message}`;
        console.error('Upload error:', err);
    }
}

// --- Processing Status Polling ---

function startPolling(jobId) {
    processingSection.hidden = false;
    resultsSection.hidden = true;

    if (pollInterval) clearInterval(pollInterval);

    pollInterval = setInterval(() => pollJobStatus(jobId), 1500);
    pollJobStatus(jobId); // Immediate first poll
}

async function pollJobStatus(jobId) {
    try {
        const res = await fetch(`${API_BASE}/api/jobs/${jobId}`);
        const job = await res.json();

        // Update progress
        const pct = (job.progress * 100).toFixed(0);
        processingProgressFill.style.width = pct + '%';
        framesProcessed.textContent = job.processed_frames;
        framesTotal.textContent = job.total_frames;

        if (job.status === 'processing') {
            processingStatus.textContent = `Analyzing frames... ${pct}%`;
        } else if (job.status === 'completed') {
            clearInterval(pollInterval);
            processingStatus.textContent = 'Processing complete!';
            processingProgressFill.style.width = '100%';
            await showResults(jobId);
        } else if (job.status === 'failed') {
            clearInterval(pollInterval);
            processingStatus.textContent = `Processing failed: ${job.error || 'Unknown error'}`;
            processingProgressFill.style.background = '#dc3545';
        }
    } catch (err) {
        console.error('Polling error:', err);
    }
}

// --- Results Display ---

async function showResults(jobId) {
    try {
        const res = await fetch(`${API_BASE}/api/jobs/${jobId}/results`);
        const results = await res.json();

        // Summary cards
        const speciesCounts = results.population_estimate.species_counts;
        document.getElementById('total-species').textContent = Object.keys(speciesCounts).length;
        document.getElementById('total-organisms').textContent = results.population_estimate.total_unique_organisms;
        document.getElementById('total-density').textContent = results.population_estimate.total_density_per_sq_meter;
        document.getElementById('processing-time').textContent =
            ((results.detection_summary.frames_processed || 0) > 0 ? 'Done' : '-');

        // Set processing time from job data
        fetch(`${API_BASE}/api/jobs/${jobId}`).then(r => r.json()).then(job => {
            document.getElementById('processing-time').textContent = job.processing_time_sec + 's';
        });

        // Video
        const video = document.getElementById('output-video');
        video.src = `${API_BASE}/api/jobs/${jobId}/video`;

        // Population table
        const tbody = document.getElementById('population-tbody');
        tbody.innerHTML = '';
        const densities = results.population_estimate.density_per_sq_meter || {};

        for (const [species, data] of Object.entries(speciesCounts)) {
            const row = document.createElement('tr');
            row.innerHTML = `
                <td><strong>${formatSpeciesName(species)}</strong></td>
                <td>${data.unique_count}</td>
                <td>${data.total_detections}</td>
                <td>${(data.avg_confidence * 100).toFixed(1)}%</td>
                <td>${data.first_seen_sec}</td>
                <td>${data.last_seen_sec}</td>
                <td>${densities[species] || '-'}</td>
            `;
            tbody.appendChild(row);
        }

        // Download buttons
        document.getElementById('download-video-btn').href = `${API_BASE}/api/jobs/${jobId}/video`;
        document.getElementById('download-csv-btn').href = `${API_BASE}/api/jobs/${jobId}/csv`;
        document.getElementById('download-json-btn').href = `${API_BASE}/api/jobs/${jobId}/results`;

        // Methodology
        document.getElementById('methodology-text').textContent =
            results.population_estimate.methodology || '';

        // Show results section
        resultsSection.hidden = false;

        // Refresh jobs list
        loadJobs();
    } catch (err) {
        console.error('Error loading results:', err);
    }
}

function formatSpeciesName(name) {
    return name.replace(/_/g, ' ').replace(/\b\w/g, c => c.toUpperCase());
}

// --- Jobs List ---

async function loadJobs() {
    try {
        const res = await fetch(`${API_BASE}/api/jobs`);
        const data = await res.json();
        const jobsList = document.getElementById('jobs-list');

        if (data.jobs.length === 0) {
            jobsList.innerHTML = '<p class="no-jobs">No previous analyses found.</p>';
            return;
        }

        jobsList.innerHTML = data.jobs.map(job => `
            <div class="job-item" onclick="loadJobResults('${job.job_id}')">
                <div>
                    <strong>Job ${job.job_id}</strong>
                    <span style="color: var(--text-muted); margin-left: 8px;">
                        ${job.duration_sec}s video, ${job.total_frames} frames
                    </span>
                </div>
                <span class="job-status ${job.status}">${job.status}</span>
            </div>
        `).join('');
    } catch (err) {
        console.error('Error loading jobs:', err);
    }
}

async function loadJobResults(jobId) {
    currentJobId = jobId;
    const res = await fetch(`${API_BASE}/api/jobs/${jobId}`);
    const job = await res.json();

    if (job.status === 'completed') {
        processingSection.hidden = true;
        await showResults(jobId);
        window.scrollTo({ top: resultsSection.offsetTop - 20, behavior: 'smooth' });
    } else if (job.status === 'processing') {
        startPolling(jobId);
    }
}

// --- Initialize ---
document.addEventListener('DOMContentLoaded', () => {
    loadJobs();
});
