import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { cleanup, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { AgentAssistantPage } from '../AgentAssistantPage';
import { setAuthToken } from '../../services/api';

function makeJsonResponse(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

describe('AgentAssistantPage integration', () => {
  beforeEach(() => {
    setAuthToken('test-jwt-token');
  });

  afterEach(() => {
    cleanup();
    setAuthToken(null);
    vi.restoreAllMocks();
  });

  it('updates textarea state, enables Run Assistant, sends POST /api/agent/query with auth, renders response, resets button, handles second query and errors', async () => {
    const user = userEvent.setup();
    let resolveFirstQuery!: (res: Response) => void;
    let queryCount = 0;

    const fetchMock = vi.spyOn(globalThis, 'fetch').mockImplementation((input, init) => {
      const url = typeof input === 'string' ? input : input.toString();
      if (url.endsWith('/api/agent/info')) {
        return Promise.resolve(
          makeJsonResponse({
            agents: [
              {
                agent: 'Model Evaluation Agent',
                tools: ['compare_models', 'get_cv_results'],
                description: 'Evaluates ML models.',
              },
            ],
            audit_log: [
              {
                audit_id: 'agt-prev',
                timestamp_utc: '2027-01-02T10:00:00+00:00',
                query: 'Previous query',
                status: 'completed',
                authorization_status: 'authorized_read_only',
                executed: true,
                tool_trace: [],
              },
            ],
          }),
        );
      }

      if (url.endsWith('/api/agent/query')) {
        queryCount += 1;
        if (queryCount === 1) {
          return new Promise<Response>((resolve) => {
            resolveFirstQuery = resolve;
          });
        }
        if (queryCount === 2) {
          return Promise.resolve(
            makeJsonResponse({
              audit_id: 'agt-second',
              timestamp_utc: '2027-01-02T10:02:00+00:00',
              query: 'Is my retinal image model trained?',
              selected_agents: ['Computer Vision Research Agent'],
              authorization_status: 'authorized_read_only',
              status: 'completed',
              executed: true,
              confirmation_required: false,
              tool_trace: [
                {
                  agent: 'Computer Vision Research Agent',
                  tool: 'check_vision_status',
                  permission: 'read_only',
                  status: 'ok',
                  duration_ms: 4.2,
                },
              ],
              execution_timeline: [
                {
                  step: 1,
                  agent: 'Computer Vision Research Agent',
                  tools: ['check_vision_status'],
                  status: 'ok',
                  duration_ms: 4.2,
                },
              ],
              synthesized_explanation: 'Retinal checkpoint exists, but inference is disabled on 512 MB Render Free Tier.',
              rag_sources: [],
              retrieved_measurements: { inference_ready: false },
              llm_mode: 'deterministic_tool_grounded_fallback',
              disclaimer: 'Educational use only.',
            }),
          );
        }
        return Promise.resolve(makeJsonResponse({ detail: 'Simulated backend error' }, 500));
      }

      return Promise.reject(new Error(`Unexpected URL: ${url} (${init?.method})`));
    });

    render(<AgentAssistantPage />);

    const textarea = await screen.findByPlaceholderText(/Analyse my dataset/i);
    const submitBtn = screen.getByRole('button', { name: /Run Assistant/i });
    expect(submitBtn).toBeDisabled();

    // Whitespace only keeps button disabled
    await user.type(textarea, '   ');
    expect(submitBtn).toBeDisabled();

    // Typing real query enables button and updates React state
    await user.clear(textarea);
    await user.type(textarea, 'Compare all three ML models.');
    expect(textarea).toHaveValue('Compare all three ML models.');
    expect(submitBtn).toBeEnabled();

    // Click Run Assistant -> button enters Executing Agents... and Cancel appears
    await user.click(submitBtn);
    expect(screen.getByRole('button', { name: /Executing Agents/i })).toBeDisabled();
    expect(screen.getByRole('button', { name: /Cancel/i })).toBeInTheDocument();

    // Verify exact POST /api/agent/query payload & Authorization header
    const postCall = fetchMock.mock.calls.find(([u]) => String(u).endsWith('/api/agent/query'));
    expect(postCall).toBeDefined();
    expect(postCall![1]?.method).toBe('POST');
    expect((postCall![1]?.headers as Record<string, string>)?.Authorization).toBe('Bearer test-jwt-token');
    expect(JSON.parse(String(postCall![1]?.body))).toEqual({
      query: 'Compare all three ML models.',
      confirm: false,
      authorization_token: null,
    });

    // Resolve first response -> explanation renders visibly & button resets
    resolveFirstQuery(
      makeJsonResponse({
        audit_id: 'agt-first',
        timestamp_utc: '2027-01-02T10:01:00+00:00',
        query: 'Compare all three ML models.',
        selected_agents: ['Model Evaluation Agent'],
        authorization_status: 'authorized_read_only',
        status: 'completed',
        executed: true,
        confirmation_required: false,
        tool_trace: [
          {
            agent: 'Model Evaluation Agent',
            tool: 'compare_models',
            permission: 'read_only',
            status: 'ok',
            duration_ms: 12.5,
          },
        ],
        execution_timeline: [
          {
            step: 1,
            agent: 'Model Evaluation Agent',
            tools: ['compare_models'],
            status: 'ok',
            duration_ms: 12.5,
          },
        ],
        synthesized_explanation: 'Logistic Regression achieved ROC-AUC 0.821 on held-out BRFSS data.',
        rag_sources: [],
        retrieved_measurements: { best_by_roc_auc: 'Logistic Regression' },
        llm_mode: 'deterministic_tool_grounded_fallback',
        disclaimer: 'Educational use only.',
      }),
    );

    expect(
      await screen.findByText(/Logistic Regression achieved ROC-AUC 0.821 on held-out BRFSS data\./i),
    ).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Run Assistant/i })).toBeEnabled();

    // Second query via suggestion chip
    await user.click(screen.getByRole('button', { name: 'Is my retinal image model trained?' }));
    expect(textarea).toHaveValue('Is my retinal image model trained?');
    expect(
      await screen.findByText(/Retinal checkpoint exists, but inference is disabled on 512 MB Render Free Tier\./i),
    ).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Run Assistant/i })).toBeEnabled();

    // Third query fails (HTTP 500) -> error shown and button resets (never stuck)
    await user.clear(textarea);
    await user.type(textarea, 'Trigger error check');
    await user.click(screen.getByRole('button', { name: /Run Assistant/i }));
    expect(await screen.findByText(/Simulated backend error/i)).toBeInTheDocument();
    await waitFor(() => {
      expect(screen.getByRole('button', { name: /Run Assistant/i })).toBeEnabled();
    });
  });

  it('shows Train Models Now for training_required and automatically re-runs query after training', async () => {
    const user = userEvent.setup();
    let trained = false;

    vi.spyOn(globalThis, 'fetch').mockImplementation((input) => {
      const url = typeof input === 'string' ? input : input.toString();
      if (url.endsWith('/api/agent/info')) {
        return Promise.resolve(makeJsonResponse({ agents: [], audit_log: [] }));
      }
      if (url.endsWith('/api/ready')) {
        return Promise.resolve(
          makeJsonResponse({
            state: trained ? 'ready' : 'training_required',
            startup_phase: 'ready',
            backend_reachable: true,
            dataset_loaded: true,
            dataset_id: 'ds-test',
            dataset_name: 'Test',
            models_trained: trained,
            models: trained ? ['Logistic Regression', 'Random Forest', 'SVM'] : [],
            trained_at_utc: trained ? '2027-01-02T10:06:00+00:00' : null,
          }),
        );
      }
      if (url.includes('/api/dataset/train')) {
        trained = true;
        return Promise.resolve(makeJsonResponse({ status: 'trained' }));
      }
      if (url.endsWith('/api/agent/query')) {
        if (!trained) {
          return Promise.resolve(
            makeJsonResponse({
              audit_id: 'agt-train-req',
              timestamp_utc: '2027-01-02T10:05:00+00:00',
              query: 'Compare all three ML models.',
              selected_agents: ['Model Evaluation Agent'],
              authorization_status: 'authorized_read_only',
              status: 'training_required',
              training_required: true,
              dataset_loaded: true,
              executed: false,
              confirmation_required: false,
              concise_result: 'Training required before executing 3 model-dependent tools.',
              tool_trace: [
                {
                  agent: 'Model Evaluation Agent',
                  tool: 'compare_models',
                  permission: 'read_only',
                  status: 'training_required',
                  duration_ms: 0,
                  error: 'Models not trained yet.',
                },
              ],
              execution_timeline: [],
              synthesized_explanation: 'Training Required: Click Train Models Now.',
              rag_sources: [],
              retrieved_measurements: {},
              llm_mode: 'pre_execution_check',
              disclaimer: 'Educational use only.',
            }),
          );
        }
        return Promise.resolve(
          makeJsonResponse({
            audit_id: 'agt-after-train',
            timestamp_utc: '2027-01-02T10:06:00+00:00',
            query: 'Compare all three ML models.',
            selected_agents: ['Model Evaluation Agent'],
            authorization_status: 'authorized_read_only',
            status: 'completed',
            training_required: false,
            dataset_loaded: true,
            executed: true,
            confirmation_required: false,
            tool_trace: [
              {
                agent: 'Model Evaluation Agent',
                tool: 'compare_models',
                permission: 'read_only',
                status: 'ok',
                duration_ms: 1.5,
              },
            ],
            execution_timeline: [],
            synthesized_explanation: 'Trained comparison complete: Random Forest ROC-AUC 0.84.',
            rag_sources: [],
            retrieved_measurements: {},
            llm_mode: 'deterministic_tool_grounded_fallback',
            disclaimer: 'Educational use only.',
          }),
        );
      }
      return Promise.reject(new Error(`Unexpected URL: ${url}`));
    });

    render(<AgentAssistantPage />);
    const textarea = await screen.findByPlaceholderText(/Analyse my dataset/i);
    await user.type(textarea, 'Compare all three ML models.');
    await user.click(screen.getByRole('button', { name: /Run Assistant/i }));

    const trainBtn = await screen.findByRole('button', { name: /Train Models Now/i });
    await user.click(trainBtn);

    expect(
      await screen.findByText(/Trained comparison complete: Random Forest ROC-AUC 0\.84\./i),
    ).toBeInTheDocument();
  });

  it('handles training failure without re-running agent query and resets Train Models Now button', async () => {
    const user = userEvent.setup();
    let agentQueryCalls = 0;

    vi.spyOn(globalThis, 'fetch').mockImplementation((input) => {
      const url = typeof input === 'string' ? input : input.toString();
      if (url.endsWith('/api/agent/info')) {
        return Promise.resolve(makeJsonResponse({ agents: [], audit_log: [] }));
      }
      if (url.endsWith('/api/ready')) {
        return Promise.resolve(
          makeJsonResponse({
            state: 'training_required',
            startup_phase: 'ready',
            backend_reachable: true,
            dataset_loaded: true,
            dataset_id: 'ds-test',
            dataset_name: 'Test',
            models_trained: false,
            models: [],
            trained_at_utc: null,
          }),
        );
      }
      if (url.includes('/api/dataset/train')) {
        return Promise.resolve(makeJsonResponse({ detail: 'Simulated training failure' }, 500));
      }
      if (url.endsWith('/api/agent/query')) {
        agentQueryCalls += 1;
        return Promise.resolve(
          makeJsonResponse({
            audit_id: 'agt-train-fail',
            timestamp_utc: '2027-01-02T10:05:00+00:00',
            query: 'Compare all three ML models.',
            selected_agents: ['Model Evaluation Agent'],
            authorization_status: 'authorized_read_only',
            status: 'training_required',
            training_required: true,
            dataset_loaded: true,
            executed: false,
            confirmation_required: false,
            concise_result: 'Training required.',
            tool_trace: [],
            execution_timeline: [],
            synthesized_explanation: 'Training Required.',
            rag_sources: [],
            retrieved_measurements: {},
            llm_mode: 'pre_execution_check',
            disclaimer: 'Educational use only.',
          }),
        );
      }
      return Promise.reject(new Error(`Unexpected URL: ${url}`));
    });

    render(<AgentAssistantPage />);
    const textarea = await screen.findByPlaceholderText(/Analyse my dataset/i);
    await user.type(textarea, 'Compare all three ML models.');
    await user.click(screen.getByRole('button', { name: /Run Assistant/i }));

    const trainBtn = await screen.findByRole('button', { name: /Train Models Now/i });
    await user.click(trainBtn);

    expect(await screen.findByText(/Simulated training failure/i)).toBeInTheDocument();
    expect(agentQueryCalls).toBe(1);
    expect(screen.getByRole('button', { name: /Train Models Now/i })).toBeEnabled();
  });
});
