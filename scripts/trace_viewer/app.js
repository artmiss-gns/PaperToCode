// DOM Elements
const dropZone = document.getElementById('drop-zone');
const fileInput = document.getElementById('file-input');
const traceContainer = document.getElementById('trace-container');

// Event Listeners for Drag & Drop
dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropZone.classList.add('dragover');
});

dropZone.addEventListener('dragleave', () => {
    dropZone.classList.remove('dragover');
});

dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('dragover');
    if (e.dataTransfer.files.length) {
        handleFile(e.dataTransfer.files[0]);
    }
});

fileInput.addEventListener('change', (e) => {
    if (e.target.files.length) {
        handleFile(e.target.files[0]);
    }
});

function handleFile(file) {
    const reader = new FileReader();
    reader.onload = (e) => {
        const text = e.target.result;
        parseAndRenderTrace(text);
    };
    reader.readAsText(file);
}

// Parsing Logic
function parseAndRenderTrace(text) {
    dropZone.style.display = 'none';
    traceContainer.style.display = 'flex';
    traceContainer.innerHTML = ''; // clear

    const lines = text.split('\n');
    let nodes = [];
    let currentNode = null;
    let traceIdsText = '';

    for (let i = 0; i < lines.length; i++) {
        const line = lines[i];
        
        if (line.startsWith('=== TRACE IDS:')) {
            traceIdsText = line.replace(/===/g, '').trim();
            continue;
        }
        
        if (line.startsWith('➤ NODE:')) {
            currentNode = {
                name: line.replace('➤ NODE:', '').trim(),
                id: '',
                inputs: '',
                reasoning: '',
                state: '',
                round: '',
                task: '',
                actions: [] // holds decisions and tools in order
            };
            nodes.push(currentNode);
        } 
        else if (currentNode) {
            if (line.startsWith('  Run ID:')) {
                // Determine if this ID belongs to the node itself or the most recently added tool action
                if (currentNode.actions.length > 0 && currentNode.actions[currentNode.actions.length - 1].type === 'tool') {
                    currentNode.actions[currentNode.actions.length - 1].id = line.replace('  Run ID:', '').trim();
                } else {
                    currentNode.id = line.replace('  Run ID:', '').trim();
                }
            }
            else if (line.startsWith('  Task:')) {
                currentNode.task = line.replace('  Task:', '').trim();
            }
            else if (line.startsWith('  Input fields:') || line.startsWith('  Input: Task =')) {
                currentNode.inputs = line.trim();
            }
            else if (line.startsWith('  Round Limits:')) {
                let roundLines = [];
                let j = i + 1;
                while (j < lines.length) {
                    if (lines[j].trim() === '' && j+1 < lines.length && (lines[j+1].startsWith('  🤖') || lines[j+1].startsWith('  🛠️') || lines[j+1].startsWith('➤') || lines[j+1].startsWith('  🧠'))) {
                        break;
                    }
                    if (lines[j].startsWith('  🤖') || lines[j].startsWith('  🛠️') || lines[j].startsWith('➤ NODE:') || lines[j].startsWith('  🧠 Reasoning:') || lines[j].startsWith('  📦 State:')) {
                        break;
                    }
                    roundLines.push(lines[j].replace(/^ {6}/, '  '));
                    j++;
                }
                currentNode.round = roundLines.join('\n').trim();
                i = j - 1;
            } 
            else if (line.startsWith('  📦 State:')) {
                let stateLines = [];
                let j = i + 1;
                while (j < lines.length) {
                    if (lines[j].trim() === '' && j+1 < lines.length && (lines[j+1].startsWith('  🤖') || lines[j+1].startsWith('  🛠️') || lines[j+1].startsWith('➤') || lines[j+1].startsWith('  🧠'))) {
                        break;
                    }
                    if (lines[j].startsWith('  🤖') || lines[j].startsWith('  🛠️') || lines[j].startsWith('➤ NODE:') || lines[j].startsWith('  🧠 Reasoning:')) {
                        break;
                    }
                    stateLines.push(lines[j].replace(/^ {8}/, ''));
                    j++;
                }
                currentNode.state = stateLines.join('\n').trim();
                i = j - 1; 
            }
            else if (line.startsWith('  🧠 Reasoning:')) {
                let reasoningLines = [];
                let j = i + 1;
                while (j < lines.length) {
                    if (lines[j].trim() === '' && j+1 < lines.length && (lines[j+1].startsWith('  🤖') || lines[j+1].startsWith('  🛠️') || lines[j+1].startsWith('➤'))) {
                        break;
                    }
                    if (lines[j].startsWith('  🤖') || lines[j].startsWith('  🛠️') || lines[j].startsWith('➤ NODE:')) {
                        break;
                    }
                    reasoningLines.push(lines[j].replace(/^ {8}/, ''));
                    j++;
                }
                currentNode.reasoning = reasoningLines.join('\n').trim();
                i = j - 1; 
            } 
            else if (line.startsWith('  🤖 Decision:')) {
                currentNode.actions.push({ type: 'decision', text: line.replace('  🤖 Decision:', '').trim() });
            } 
            else if (line.startsWith('  🤖 Response:')) {
                currentNode.actions.push({ type: 'response', text: line.replace('  🤖 Response:', '').trim() });
            } 
            else if (line.trim().startsWith('🛠️  Executed')) {
                currentNode.actions.push({ type: 'tool', text: line.replace('  🛠️  Executed', '').trim(), id: '', inputs: '', outputs: '' });
            }
            else if (line.trim().startsWith('📥 Inputs:')) {
                let inLines = [];
                let j = i + 1;
                while (j < lines.length) {
                    if (lines[j].trim() === '' && j+1 < lines.length && (lines[j+1].startsWith('  🤖') || lines[j+1].startsWith('  🛠️') || lines[j+1].startsWith('➤') || lines[j+1].startsWith('    📤'))) {
                        break;
                    }
                    if (lines[j].startsWith('  🤖') || lines[j].startsWith('  🛠️') || lines[j].startsWith('➤ NODE:') || lines[j].trim().startsWith('📤 Outputs:')) {
                        break;
                    }
                    inLines.push(lines[j].replace(/^ {6}/, ''));
                    j++;
                }
                if (currentNode.actions.length > 0) {
                    currentNode.actions[currentNode.actions.length - 1].inputs = inLines.join('\n').trim();
                }
                i = j - 1;
            }
            else if (line.trim().startsWith('📤 Outputs:')) {
                let outLines = [];
                let j = i + 1;
                while (j < lines.length) {
                    if (lines[j].trim() === '' && j+1 < lines.length && (lines[j+1].startsWith('  🤖') || lines[j+1].startsWith('  🛠️') || lines[j+1].startsWith('➤'))) {
                        break;
                    }
                    if (lines[j].startsWith('  🤖') || lines[j].startsWith('  🛠️') || lines[j].startsWith('➤ NODE:')) {
                        break;
                    }
                    outLines.push(lines[j].replace(/^ {6}/, ''));
                    j++;
                }
                if (currentNode.actions.length > 0) {
                    currentNode.actions[currentNode.actions.length - 1].outputs = outLines.join('\n').trim();
                }
                i = j - 1;
            }
        }
    }

    renderNodes(nodes, traceIdsText);
}

// Rendering Logic
function renderNodes(nodes, traceIdsText) {
    const traceIdsHeader = document.getElementById('trace-ids-header');
    if (traceIdsHeader) {
        traceIdsHeader.textContent = traceIdsText;
        traceIdsHeader.style.textAlign = 'center';
        traceIdsHeader.style.marginTop = '10px';
        traceIdsHeader.style.fontFamily = 'monospace';
        traceIdsHeader.style.color = '#aaa';
        traceIdsHeader.style.fontSize = '0.9rem';
    }

    // Post-process: merge tool inputs/outputs into the decision nodes
    for (let i = 1; i < nodes.length; i++) {
        if (nodes[i].name.endsWith('_tools')) {
            const agentNode = nodes[i - 1];
            let decisionIdx = 0;
            nodes[i].actions.forEach(toolAction => {
                if (toolAction.type === 'tool') {
                    while (decisionIdx < agentNode.actions.length && agentNode.actions[decisionIdx].type !== 'decision') {
                        decisionIdx++;
                    }
                    if (decisionIdx < agentNode.actions.length) {
                        agentNode.actions[decisionIdx].inputs = toolAction.inputs;
                        agentNode.actions[decisionIdx].outputs = toolAction.outputs;
                        decisionIdx++;
                    }
                    // Remove from tool node to avoid duplication
                    toolAction.inputs = '';
                    toolAction.outputs = '';
                }
            });
        }
    }

    nodes.forEach((node, index) => {
        const isToolNode = node.name.endsWith('_tools');
        
        // Determine node color theme
        let colorVar = 'var(--color-default)';
        const nameLower = node.name.toLowerCase();
        if (nameLower.includes('manager')) colorVar = 'var(--color-manager)';
        else if (nameLower.includes('coder')) colorVar = 'var(--color-coder)';
        else if (nameLower.includes('tester')) colorVar = 'var(--color-tester)';

        const card = document.createElement('div');
        card.className = isToolNode ? 'tool-node-card' : 'node-card';
        card.style.setProperty('--node-color', colorVar);
        card.style.animationDelay = `${index * 0.05}s`;

        let html = `
            <div class="node-header" ${isToolNode ? 'style="margin-bottom:0.5rem; padding-bottom:0.5rem;"' : ''}>
                <div class="node-name" ${isToolNode ? 'style="font-size: 1rem;"' : ''}>${node.name}</div>
        `;
        
        if (!isToolNode) {
            if (node.task && node.task !== 'Unknown') {
                html += `<div class="task-title">${escapeHTML(node.task)}</div>`;
            }
        }
        
        if (node.id) {
            html += `<div class="node-id" style="font-size: 0.7em; color: #888; font-family: monospace; margin-top: 4px;">ID: ${node.id}</div>`;
        }
        html += `</div>`;

        if (!isToolNode) {
            // Rounds Accordion (Separate and Minimized)
            if (node.round && node.round !== 'N/A') {
                html += `
                    <details class="accordion rounds">
                        <summary>Round Limits</summary>
                        <div class="accordion-content">${escapeHTML(node.round)}</div>
                    </details>
                `;
            }

            if (node.state) {
                html += `
                    <details class="accordion state">
                        <summary>Node State (Inputs)</summary>
                        <div class="accordion-content">${escapeHTML(node.state)}</div>
                    </details>
                `;
            } else if (node.inputs) {
                html += `<div class="node-inputs">${escapeHTML(node.inputs)}</div>`;
            }

            if (node.reasoning) {
                html += `
                    <details class="accordion reasoning">
                        <summary>Internal Reasoning</summary>
                        <div class="accordion-content">${escapeHTML(node.reasoning)}</div>
                    </details>
                `;
            }
        }

        if (node.actions.length > 0) {
            html += `<div class="action-list">`;
            node.actions.forEach(action => {
                let className = '';
                if (action.type === 'decision') className = 'action-decision';
                else if (action.type === 'tool') className = 'action-tool';
                else if (action.type === 'response') className = 'action-response';

                let formattedText = escapeHTML(action.text);
                if (action.type === 'decision') {
                     formattedText = formattedText.replace(/^([a-zA-Z0-9_]+)\(/, '<span class="function">$1</span>(');
                }

                let htmlInner = `<div style="margin-bottom: 0.25rem;">${formattedText}</div>`;
                if (action.id) {
                    htmlInner += `<div style="font-size: 0.7em; color: #888; font-family: monospace; margin-bottom: 0.25rem;">ID: ${action.id}</div>`;
                }
                
                if (action.inputs && action.inputs.trim() !== '') {
                     htmlInner += `
                        <details class="accordion state" style="margin-top: 0.5rem; background: rgba(0,0,0,0.2);">
                            <summary style="padding: 0.4rem 0.5rem; font-size: 0.85rem;">📥 Inputs</summary>
                            <div class="accordion-content" style="font-size: 0.85rem;">${escapeHTML(action.inputs)}</div>
                        </details>
                     `;
                }
                if (action.outputs && action.outputs.trim() !== '') {
                     htmlInner += `
                        <details class="accordion state" style="margin-top: 0.5rem; background: rgba(0,0,0,0.2);">
                            <summary style="padding: 0.4rem 0.5rem; font-size: 0.85rem;">📤 Outputs</summary>
                            <div class="accordion-content" style="font-size: 0.85rem;">${escapeHTML(action.outputs)}</div>
                        </details>
                     `;
                }

                html += `<div class="action-item ${className}"><div style="flex: 1; min-width: 0;">${htmlInner}</div></div>`;
            });
            html += `</div>`;
        }

        card.innerHTML = html;
        traceContainer.appendChild(card);
    });
}

function escapeHTML(str) {
    return str.replace(/[&<>'"]/g, 
        tag => ({
            '&': '&amp;',
            '<': '&lt;',
            '>': '&gt;',
            "'": '&#39;',
            '"': '&quot;'
        }[tag])
    );
}
