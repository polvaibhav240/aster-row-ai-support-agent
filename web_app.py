#!/usr/bin/env python3
"""
Aster & Row — AI Customer Support Web Application
A lightweight, zero-dependency presentation layer over the existing AsterRowAgent.
"""

import os
import sys
import json
import argparse
from pathlib import Path
from http.server import HTTPServer, BaseHTTPRequestHandler
from typing import Optional, Dict, Any

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agent import AsterRowAgent
from src.llm_client import MockLLMClient, GoogleGenAIClient, load_env_file

# Embedded Single-Page Application (HTML, CSS, JS)
HTML_UI = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Aster & Row — Customer Support Assistant</title>
  <style>
    :root {
      --primary: #0f766e;
      --primary-hover: #115e59;
      --primary-light: #f0fdfa;
      --primary-border: #ccfbf1;
      --bg: #f8fafc;
      --surface: #ffffff;
      --text: #0f172a;
      --text-muted: #64748b;
      --border: #e2e8f0;
      --user-bubble: #0f766e;
      --user-text: #ffffff;
      --agent-bubble: #ffffff;
      --agent-text: #1e293b;
      --citation-bg: #f1f5f9;
      --citation-text: #334155;
      --citation-border: #cbd5e1;
      --warning-bg: #fffbeb;
      --warning-border: #fde68a;
      --warning-text: #92400e;
      --error-bg: #fef2f2;
      --error-border: #fecaca;
      --error-text: #991b1b;
      --shadow-sm: 0 1px 2px 0 rgb(0 0 0 / 0.05);
      --shadow-md: 0 4px 6px -1px rgb(0 0 0 / 0.1), 0 2px 4px -2px rgb(0 0 0 / 0.1);
      --radius: 12px;
    }

    * {
      box-sizing: border-box;
      margin: 0;
      padding: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }

    body {
      background-color: var(--bg);
      color: var(--text);
      display: flex;
      justify-content: center;
      align-items: center;
      min-height: 100vh;
      padding: 16px;
    }

    .app-container {
      width: 100%;
      max-width: 900px;
      height: 92vh;
      background: var(--surface);
      border-radius: var(--radius);
      box-shadow: var(--shadow-md);
      border: 1px solid var(--border);
      display: flex;
      flex-direction: column;
      overflow: hidden;
    }

    /* Header */
    .chat-header {
      padding: 16px 24px;
      border-bottom: 1px solid var(--border);
      background: #ffffff;
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 12px;
    }

    .brand-section {
      display: flex;
      align-items: center;
      gap: 12px;
    }

    .brand-logo {
      width: 42px;
      height: 42px;
      background: linear-gradient(135deg, #0f766e, #134e4a);
      color: white;
      border-radius: 10px;
      display: flex;
      align-items: center;
      justify-content: center;
      font-weight: 700;
      font-size: 20px;
      letter-spacing: -0.5px;
      box-shadow: var(--shadow-sm);
    }

    .brand-info h1 {
      font-size: 17px;
      font-weight: 700;
      color: var(--text);
      display: flex;
      align-items: center;
      gap: 8px;
    }

    .status-badge {
      font-size: 11px;
      padding: 2px 8px;
      background: #dcfce7;
      color: #166534;
      border-radius: 12px;
      font-weight: 600;
    }

    .brand-info p {
      font-size: 12px;
      color: var(--text-muted);
    }

    .header-actions {
      display: flex;
      align-items: center;
      gap: 10px;
    }

    .mode-select {
      font-size: 12px;
      padding: 6px 10px;
      border-radius: 6px;
      border: 1px solid var(--border);
      background: var(--bg);
      color: var(--text);
      cursor: pointer;
      outline: none;
    }

    .btn-secondary {
      font-size: 12px;
      font-weight: 600;
      padding: 7px 12px;
      border-radius: 6px;
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--text);
      cursor: pointer;
      transition: all 0.15s ease;
      display: flex;
      align-items: center;
      gap: 6px;
    }

    .btn-secondary:hover {
      background: var(--bg);
      border-color: #cbd5e1;
    }

    /* Message Area */
    .chat-messages {
      flex: 1;
      padding: 24px;
      overflow-y: auto;
      display: flex;
      flex-direction: column;
      gap: 18px;
      background: #fafaf9;
    }

    /* Welcome / Quick Queries Card */
    .quick-start-box {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 20px;
      margin-bottom: 8px;
      box-shadow: var(--shadow-sm);
    }

    .quick-start-box h2 {
      font-size: 15px;
      font-weight: 600;
      margin-bottom: 6px;
      color: var(--text);
    }

    .quick-start-box p {
      font-size: 13px;
      color: var(--text-muted);
      margin-bottom: 14px;
      line-height: 1.4;
    }

    .chips-container {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }

    .chip-btn {
      background: var(--primary-light);
      color: var(--primary);
      border: 1px solid var(--primary-border);
      border-radius: 20px;
      padding: 6px 14px;
      font-size: 12px;
      font-weight: 500;
      cursor: pointer;
      transition: all 0.15s ease;
    }

    .chip-btn:hover {
      background: #ccfbf1;
      border-color: #99f6e4;
      transform: translateY(-1px);
    }

    /* Chat Messages */
    .message-row {
      display: flex;
      flex-direction: column;
      max-width: 82%;
    }

    .message-row.user {
      align-self: flex-end;
      align-items: flex-end;
    }

    .message-row.agent {
      align-self: flex-start;
      align-items: flex-start;
    }

    .sender-label {
      font-size: 11px;
      font-weight: 600;
      color: var(--text-muted);
      margin-bottom: 4px;
      padding: 0 4px;
    }

    .message-bubble {
      padding: 14px 18px;
      border-radius: 14px;
      font-size: 14px;
      line-height: 1.55;
      box-shadow: var(--shadow-sm);
      word-wrap: break-word;
      white-space: pre-wrap;
    }

    .message-row.user .message-bubble {
      background: var(--user-bubble);
      color: var(--user-text);
      border-bottom-right-radius: 4px;
    }

    .message-row.agent .message-bubble {
      background: var(--agent-bubble);
      color: var(--agent-text);
      border: 1px solid var(--border);
      border-bottom-left-radius: 4px;
    }

    /* Markdown Formatted Text inside Bubble */
    .message-bubble p {
      margin-bottom: 8px;
    }
    .message-bubble p:last-child {
      margin-bottom: 0;
    }
    .message-bubble ul, .message-bubble ol {
      margin: 6px 0 6px 20px;
    }
    .message-bubble li {
      margin-bottom: 4px;
    }
    .message-bubble strong {
      font-weight: 600;
    }

    /* Citations Block */
    .citations-block {
      margin-top: 10px;
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      align-items: center;
    }

    .citations-label {
      font-size: 11px;
      font-weight: 700;
      color: var(--text-muted);
      text-transform: uppercase;
      letter-spacing: 0.5px;
    }

    .citation-tag {
      background: var(--citation-bg);
      color: var(--citation-text);
      border: 1px solid var(--citation-border);
      border-radius: 6px;
      padding: 3px 8px;
      font-size: 11px;
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      display: inline-flex;
      align-items: center;
      gap: 4px;
    }

    .citation-tag::before {
      content: "📄";
      font-size: 10px;
    }

    /* Handoff Banner */
    .handoff-alert {
      margin-top: 10px;
      background: var(--warning-bg);
      border: 1px solid var(--warning-border);
      color: var(--warning-text);
      padding: 10px 14px;
      border-radius: 8px;
      font-size: 12px;
      font-weight: 500;
      display: flex;
      align-items: center;
      gap: 8px;
      width: 100%;
    }

    /* Typing Indicator */
    .typing-row {
      align-self: flex-start;
      display: flex;
      align-items: center;
      gap: 10px;
      padding: 8px 14px;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 14px;
      box-shadow: var(--shadow-sm);
    }

    .typing-dots {
      display: flex;
      gap: 4px;
    }

    .typing-dot {
      width: 7px;
      height: 7px;
      background: var(--primary);
      border-radius: 50%;
      animation: bounce 1.4s infinite ease-in-out both;
    }

    .typing-dot:nth-child(1) { animation-delay: -0.32s; }
    .typing-dot:nth-child(2) { animation-delay: -0.16s; }

    @keyframes bounce {
      0%, 80%, 100% { transform: scale(0); opacity: 0.4; }
      40% { transform: scale(1); opacity: 1; }
    }

    .typing-text {
      font-size: 12px;
      color: var(--text-muted);
      font-weight: 500;
    }

    /* Error Toast */
    .error-banner {
      background: var(--error-bg);
      border: 1px solid var(--error-border);
      color: var(--error-text);
      padding: 10px 16px;
      margin: 0 24px;
      border-radius: 8px;
      font-size: 13px;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }

    /* Input Footer */
    .chat-footer {
      padding: 16px 24px;
      border-top: 1px solid var(--border);
      background: #ffffff;
    }

    .input-form {
      display: flex;
      gap: 10px;
      align-items: flex-end;
    }

    .input-box {
      flex: 1;
      resize: none;
      min-height: 44px;
      max-height: 120px;
      padding: 12px 16px;
      border: 1px solid var(--border);
      border-radius: 10px;
      font-size: 14px;
      outline: none;
      transition: border-color 0.15s ease;
      line-height: 1.4;
    }

    .input-box:focus {
      border-color: var(--primary);
      box-shadow: 0 0 0 3px rgba(15, 118, 110, 0.1);
    }

    .btn-send {
      height: 44px;
      padding: 0 20px;
      background: var(--primary);
      color: white;
      border: none;
      border-radius: 10px;
      font-size: 14px;
      font-weight: 600;
      cursor: pointer;
      display: flex;
      align-items: center;
      justify-content: center;
      gap: 6px;
      transition: background-color 0.15s ease;
    }

    .btn-send:hover:not(:disabled) {
      background: var(--primary-hover);
    }

    .btn-send:disabled {
      background: #94a3b8;
      cursor: not-allowed;
    }

    .footer-hint {
      font-size: 11px;
      color: var(--text-muted);
      margin-top: 8px;
      display: flex;
      justify-content: space-between;
    }

    @media (max-width: 640px) {
      body {
        padding: 0;
      }
      .app-container {
        height: 100vh;
        border-radius: 0;
        border: none;
      }
      .message-row {
        max-width: 92%;
      }
    }
  </style>
</head>
<body>
  <div class="app-container">
    <!-- Header -->
    <header class="chat-header">
      <div class="brand-section">
        <div class="brand-logo">A&R</div>
        <div class="brand-info">
          <h1>Aster &amp; Row Support <span class="status-badge" id="statusBadge">Active</span></h1>
          <p>Official AI Support Assistant for bags, drinkware, &amp; accessories</p>
        </div>
      </div>
      <div class="header-actions">
        <select id="modeSelect" class="mode-select" title="Select LLM Engine">
          <option value="auto">Engine: Default (Gemini / Auto)</option>
          <option value="mock">Engine: Deterministic Mock LLM</option>
        </select>
        <button id="newChatBtn" class="btn-secondary" title="Start a fresh conversation">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 12a9 9 0 0 1 9-9 9.75 9.75 0 0 1 6.74 2.74L21 8"/><path d="M21 3v5h-5"/><path d="M21 12a9 9 0 0 1-9 9 9.75 9.75 0 0 1-6.74-2.74L3 16"/><path d="M3 21v-5h5"/></svg>
          New Chat
        </button>
      </div>
    </header>

    <!-- Error Banner (Hidden by default) -->
    <div id="errorBanner" class="error-banner" style="display: none;">
      <span id="errorMessage">An error occurred</span>
      <button onclick="dismissError()" style="background:none; border:none; color:inherit; cursor:pointer; font-size:16px;">&times;</button>
    </div>

    <!-- Messages Container -->
    <main class="chat-messages" id="messagesContainer">
      <!-- Quick Start Box -->
      <div class="quick-start-box" id="quickStartBox">
        <h2>👋 Welcome to Aster &amp; Row Customer Support</h2>
        <p>I can help you with store policies, product care instructions, shipping delivery estimates, and real-time order tracking.</p>
        <div class="chips-container">
          <button class="chip-btn" onclick="sendQuickPrompt('What is your return policy?')">Standard Return Window</button>
          <button class="chip-btn" onclick="sendQuickPrompt('Where is ORD-1007 and when will it arrive?')">Track Order ORD-1007</button>
          <button class="chip-btn" onclick="sendQuickPrompt('Can I put the Breeze Tumbler in the dishwasher?')">Breeze Tumbler Care</button>
          <button class="chip-btn" onclick="sendQuickPrompt('Do you ship internationally to Toronto?')">Canada Shipping</button>
          <button class="chip-btn" onclick="sendQuickPrompt('Do Aster & Row gift cards expire?')">Gift Cards Policy</button>
          <button class="chip-btn" onclick="sendQuickPrompt('Do you have a lifetime warranty?')">Warranty Coverage</button>
        </div>
      </div>
    </main>

    <!-- Input Footer -->
    <footer class="chat-footer">
      <form class="input-form" id="chatForm" onsubmit="handleFormSubmit(event)">
        <textarea
          id="messageInput"
          class="input-box"
          placeholder="Ask a question or provide your order ID (e.g. ORD-1007)..."
          rows="1"
          required
        ></textarea>
        <button type="submit" class="btn-send" id="sendBtn">
          <span>Send</span>
          <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="22" y1="2" x2="11" y2="13"/><polygon points="22 2 15 22 11 13 2 9 22 2"/></svg>
        </button>
      </form>
      <div class="footer-hint">
        <span>Press <strong>Enter</strong> to send, <strong>Shift + Enter</strong> for a new line</span>
        <span id="sessionDisplay">Session: live_web_session</span>
      </div>
    </footer>
  </div>

  <script>
    let sessionId = 'web_session_' + Math.random().toString(36).substring(2, 9);
    document.getElementById('sessionDisplay').innerText = 'Session: ' + sessionId;

    const messagesContainer = document.getElementById('messagesContainer');
    const messageInput = document.getElementById('messageInput');
    const sendBtn = document.getElementById('sendBtn');
    const modeSelect = document.getElementById('modeSelect');
    const errorBanner = document.getElementById('errorBanner');
    const errorMessage = document.getElementById('errorMessage');

    // Auto-grow textarea
    messageInput.addEventListener('input', function() {
      this.style.height = 'auto';
      this.style.height = Math.min(this.scrollHeight, 120) + 'px';
    });

    // Enter to submit (Shift+Enter for newline)
    messageInput.addEventListener('keydown', function(e) {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        handleFormSubmit(e);
      }
    });

    document.getElementById('newChatBtn').addEventListener('click', async () => {
      try {
        await fetch('/api/reset', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ session_id: sessionId })
        });
      } catch(e) {}
      sessionId = 'web_session_' + Math.random().toString(36).substring(2, 9);
      document.getElementById('sessionDisplay').innerText = 'Session: ' + sessionId;
      messagesContainer.innerHTML = '';
      
      // Re-add welcome box
      const welcome = document.createElement('div');
      welcome.className = 'quick-start-box';
      welcome.innerHTML = `
        <h2>👋 New Conversation Started</h2>
        <p>How can I assist you with Aster &amp; Row products or orders today?</p>
        <div class="chips-container">
          <button class="chip-btn" onclick="sendQuickPrompt('What is your return policy?')">Standard Return Window</button>
          <button class="chip-btn" onclick="sendQuickPrompt('Where is ORD-1007 and when will it arrive?')">Track Order ORD-1007</button>
          <button class="chip-btn" onclick="sendQuickPrompt('Can I put the Breeze Tumbler in the dishwasher?')">Breeze Tumbler Care</button>
          <button class="chip-btn" onclick="sendQuickPrompt('Do you ship internationally to Canada?')">Canada Shipping</button>
        </div>
      `;
      messagesContainer.appendChild(welcome);
    });

    function dismissError() {
      errorBanner.style.display = 'none';
    }

    function showError(msg) {
      errorMessage.innerText = msg;
      errorBanner.style.display = 'flex';
      setTimeout(() => { errorBanner.style.display = 'none'; }, 6000);
    }

    function sendQuickPrompt(text) {
      messageInput.value = text;
      handleFormSubmit(new Event('submit'));
    }

    function formatText(text) {
      if (!text) return '';
      // Escape HTML
      let formatted = text
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;");

      // Format bold: **text**
      formatted = formatted.replace(/\\*\\*(.*?)\\*\\*/g, '<strong>$1</strong>');

      return formatted;
    }

    function appendMessage(role, text, citations = [], handoffRequired = false) {
      const row = document.createElement('div');
      row.className = `message-row ${role}`;

      const sender = document.createElement('div');
      sender.className = 'sender-label';
      sender.innerText = role === 'user' ? 'Customer' : 'Aster & Row Support';
      row.appendChild(sender);

      const bubble = document.createElement('div');
      bubble.className = 'message-bubble';
      bubble.innerHTML = formatText(text);

      // Citations
      if (citations && citations.length > 0) {
        const citBlock = document.createElement('div');
        citBlock.className = 'citations-block';
        
        const label = document.createElement('span');
        label.className = 'citations-label';
        label.innerText = 'Sources:';
        citBlock.appendChild(label);

        citations.forEach(c => {
          const tag = document.createElement('span');
          tag.className = 'citation-tag';
          tag.innerText = c;
          citBlock.appendChild(tag);
        });
        bubble.appendChild(citBlock);
      }

      // Handoff Banner
      if (handoffRequired) {
        const handoff = document.createElement('div');
        handoff.className = 'handoff-alert';
        handoff.innerHTML = `<span>⚠️</span><span><strong>Human Support Specialist Recommended</strong> — A customer specialist will review your request.</span>`;
        bubble.appendChild(handoff);
      }

      row.appendChild(bubble);
      messagesContainer.appendChild(row);
      messagesContainer.scrollTop = messagesContainer.scrollHeight;
    }

    function showTypingIndicator() {
      const typingRow = document.createElement('div');
      typingRow.className = 'typing-row';
      typingRow.id = 'typingIndicator';
      typingRow.innerHTML = `
        <div class="typing-dots">
          <div class="typing-dot"></div>
          <div class="typing-dot"></div>
          <div class="typing-dot"></div>
        </div>
        <span class="typing-text">Aster &amp; Row Assistant is typing...</span>
      `;
      messagesContainer.appendChild(typingRow);
      messagesContainer.scrollTop = messagesContainer.scrollHeight;
    }

    function removeTypingIndicator() {
      const el = document.getElementById('typingIndicator');
      if (el) el.remove();
    }

    async function handleFormSubmit(e) {
      e.preventDefault();
      const text = messageInput.value.trim();
      if (!text) return;

      // Hide quick start box on first message
      const qBox = document.getElementById('quickStartBox');
      if (qBox) qBox.style.display = 'none';

      // Append user message
      appendMessage('user', text);
      messageInput.value = '';
      messageInput.style.height = 'auto';
      messageInput.disabled = true;
      sendBtn.disabled = true;
      showTypingIndicator();

      const useMock = modeSelect.value === 'mock';

      try {
        const res = await fetch('/api/chat', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            message: text,
            session_id: sessionId,
            use_mock: useMock
          })
        });

        removeTypingIndicator();

        if (!res.ok) {
          throw new Error(`Server returned HTTP ${res.status}`);
        }

        const data = await res.json();
        appendMessage('agent', data.answer, data.citations, data.handoff_required);
      } catch (err) {
        removeTypingIndicator();
        showError('Unable to get response from server: ' + err.message);
        appendMessage('agent', 'I encountered a connection issue while processing your request. Please try again.', [], false);
      } finally {
        messageInput.disabled = false;
        sendBtn.disabled = false;
        messageInput.focus();
      }
    }
  </script>
</body>
</html>
"""


class SupportWebHandler(BaseHTTPRequestHandler):
    """HTTP request handler for Aster & Row support UI and API."""

    agent: AsterRowAgent
    mock_agent: Optional[AsterRowAgent] = None

    def log_message(self, format: str, *args: Any) -> None:
        """Custom clean logging to avoid cluttering output."""
        sys.stderr.write(f"[{self.log_date_time_string()}] {self.command} {self.path} {args[1]}\n")

    def _send_json(self, status_code: int, data: Dict[str, Any]) -> None:
        payload = json.dumps(data).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(payload)

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            payload = HTML_UI.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        elif self.path == "/api/health":
            self._send_json(200, {
                "status": "ok",
                "app": "Aster & Row Customer Support Agent",
                "mode": "gemini" if isinstance(self.agent.llm_client, GoogleGenAIClient) else "mock",
            })
        else:
            self.send_error(404, "Not Found")

    def do_POST(self) -> None:
        if self.path == "/api/chat":
            content_length = int(self.headers.get("Content-Length", 0))
            body_bytes = self.rfile.read(content_length)
            try:
                data = json.loads(body_bytes.decode("utf-8"))
            except Exception:
                self._send_json(400, {"error": "Invalid JSON body"})
                return

            user_message = data.get("message", "")
            session_id = data.get("session_id", "web_default_session")
            use_mock = data.get("use_mock", False)

            # Choose agent instance based on request flag
            active_agent = self.mock_agent if (use_mock and self.mock_agent) else self.agent

            try:
                response = active_agent.handle_message(user_message, session_id=session_id)
                self._send_json(200, {
                    "answer": response.answer,
                    "citations": response.citations,
                    "handoff_required": response.handoff_required,
                    "tool_used": response.tool_used,
                    "retrieved_sources": response.retrieved_sources,
                })
            except Exception as e:
                self._send_json(500, {"error": f"Internal agent error: {str(e)}"})

        elif self.path == "/api/reset":
            content_length = int(self.headers.get("Content-Length", 0))
            body_bytes = self.rfile.read(content_length)
            try:
                data = json.loads(body_bytes.decode("utf-8")) if content_length > 0 else {}
            except Exception:
                data = {}

            session_id = data.get("session_id")
            if session_id:
                self.agent.session_manager.clear_session(session_id)
                if self.mock_agent:
                    self.mock_agent.session_manager.clear_session(session_id)

            self._send_json(200, {"status": "cleared", "session_id": session_id})
        else:
            self.send_error(404, "Not Found")


def create_server(host: str = "127.0.0.1", port: int = 8000, force_mock: bool = False) -> HTTPServer:
    """Instantiates the HTTP server with AsterRowAgent configured."""
    load_env_file()

    if force_mock:
        agent = AsterRowAgent(llm_client=MockLLMClient())
    else:
        agent = AsterRowAgent()

    mock_agent = AsterRowAgent(llm_client=MockLLMClient())

    SupportWebHandler.agent = agent
    SupportWebHandler.mock_agent = mock_agent

    server = HTTPServer((host, port), SupportWebHandler)
    return server


def main():
    parser = argparse.ArgumentParser(description="Aster & Row AI Support Web Server")
    parser.add_argument("--host", default="127.0.0.1", help="Host address to bind (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind (default: 8000)")
    parser.add_argument("--mock", action="store_true", help="Force MockLLMClient mode")
    args = parser.parse_args()

    server = create_server(host=args.host, port=args.port, force_mock=args.mock)
    mode = "Mock LLM Mode" if args.mock else "Default / Gemini Mode"
    print("\n" + "=" * 65)
    print("      ASTER & ROW — AI CUSTOMER SUPPORT WEB SERVER")
    print("=" * 65)
    print(f"  • Server URL: http://{args.host}:{args.port}")
    print(f"  • Engine:     {mode}")
    print("=" * 65)
    print("Press Ctrl+C to stop the server.\n")

    try:
        server.serve_forever()
    except (KeyboardInterrupt, SystemExit):
        print("\nShutting down web server gracefully...")
        server.server_close()


if __name__ == "__main__":
    main()
