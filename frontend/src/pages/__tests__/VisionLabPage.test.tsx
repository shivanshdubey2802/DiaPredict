import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest';
import { cleanup, render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { VisionLabPage } from '../VisionLabPage';

beforeAll(() => {
  if (typeof globalThis.ResizeObserver === 'undefined') {
    globalThis.ResizeObserver = class ResizeObserver {
      observe() {}
      unobserve() {}
      disconnect() {}
    };
  }
});

function makeJsonResponse(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

describe('VisionLabPage cloud mode', () => {
  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
  });

  it('shows 4 separate statuses, blocks Windows paths from being sent to Render, and disables verification/training', async () => {
    const user = userEvent.setup();
    const fetchMock = vi.spyOn(globalThis, 'fetch').mockImplementation((input) => {
      const url = typeof input === 'string' ? input : input.toString();
      if (url.endsWith('/api/vision/status')) {
        return Promise.resolve(
          makeJsonResponse({
            inference_ready: false,
            render_memory_limited: true,
            inference_unavailable_reason: 'Disabled on 512 MB Free Tier.',
            dataset_validated: false,
            training_mode: 'cpu_lite',
            status: 'inference_unavailable_memory_limit',
            dataset: {
              available: false,
              validation_passed: false,
              csv_exists: false,
              images_dir_exists: false,
              n_rows: 0,
              n_images: 0,
              class_counts: {},
              expected_path: 'D:\\Datasets\\aptos2019',
              missing_files: ['train.csv', 'train_images/'],
              validation_errors: [],
            },
            checkpoint_exists: true,
            checkpoint_path: 'models/vision/efficientnet_b0_aptos.pt',
            environment: { torch: '2.16.0', torchvision_installed: true, cuda_available: false },
            classes: { '0': 'No DR', '1': 'Mild', '2': 'Moderate', '3': 'Severe', '4': 'Proliferative DR' },
            governance: {
              dataset_name: 'APTOS 2019',
              source: 'Kaggle',
              url: 'https://www.kaggle.com/competitions/aptos2019-blindness-detection',
              terms_and_restrictions: 'Non-commercial research.',
              population_limitations: 'India clinics.',
            },
            disclaimer: 'Educational use only.',
          }),
        );
      }
      if (url.endsWith('/api/vision/training-status')) {
        return Promise.resolve(
          makeJsonResponse({
            status: 'completed',
            current_epoch: 5,
            total_epochs: 5,
            dataset_available: false,
            dataset_validated: false,
            training_mode: 'cpu_lite',
            stale_without_dataset: true,
            history: [],
          }),
        );
      }
      if (url.endsWith('/api/vision/evaluation')) {
        return Promise.resolve(makeJsonResponse({ status: 'pending', message: 'Pending', disclaimer: 'Educational' }));
      }
      if (url.endsWith('/api/vision/experiments')) {
        return Promise.resolve(makeJsonResponse({ status: 'pending', experiments: [] }));
      }
      return Promise.reject(new Error(`Unexpected URL: ${url}`));
    });

    render(<VisionLabPage />);

    expect(await screen.findByText('Dataset Not Configured')).toBeInTheDocument();
    expect(screen.getByText('Browser Folder Inspected')).toBeInTheDocument();
    expect(screen.getByText('Required Files Found')).toBeInTheDocument();
    expect(screen.getByText('Backend Path Configured')).toBeInTheDocument();
    expect(screen.getByText('Blocked (Cloud Mode)')).toBeInTheDocument();
    expect(screen.getByText('Backend Validation Passed')).toBeInTheDocument();
    expect(screen.getByText('Blocked / Not Validated')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Browse Dataset Folder/i })).not.toBeInTheDocument();
    expect(screen.queryByText(/Epoch 5\/5/i)).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Verify Splits & Tensor Preprocessing/i })).toBeDisabled();

    // Entering a Windows path in cloud mode must block locally and NOT send to Render
    const pathInput = screen.getByPlaceholderText(/D:\\Datasets\\aptos2019/i);
    await user.type(pathInput, 'D:\\Datasets\\aptos2019');
    await user.click(screen.getByRole('button', { name: /Validate & Set Folder/i }));
    expect(
      await screen.findByText(/Do not send Windows paths to Render/i),
    ).toBeInTheDocument();
    expect(fetchMock.mock.calls.some(([u]) => String(u).endsWith('/api/vision/dataset-path'))).toBe(false);
  });

  it('supports Synthetic Demo Mode across tabs without mutating backend state and restores real mode on exit', async () => {
    const user = userEvent.setup();
    const fetchMock = vi.spyOn(globalThis, 'fetch').mockImplementation((input) => {
      const url = typeof input === 'string' ? input : input.toString();
      if (url.endsWith('/api/vision/status')) {
        return Promise.resolve(
          makeJsonResponse({
            inference_ready: false,
            render_memory_limited: true,
            inference_unavailable_reason: 'Disabled on 512 MB Free Tier.',
            dataset_validated: false,
            training_mode: 'cpu_lite',
            status: 'inference_unavailable_memory_limit',
            dataset: {
              available: false,
              validation_passed: false,
              csv_exists: false,
              images_dir_exists: false,
              n_rows: 0,
              n_images: 0,
              class_counts: {},
              expected_path: 'D:\\Datasets\\aptos2019',
              missing_files: ['train.csv', 'train_images/'],
              validation_errors: ['Dataset root directory does not exist: D:\\Datasets\\aptos2019'],
            },
            checkpoint_exists: false,
            checkpoint_path: 'models/vision/efficientnet_b0_aptos.pt',
            environment: { torch: '2.16.0', torchvision_installed: true, cuda_available: false },
            classes: { '0': 'No DR', '1': 'Mild', '2': 'Moderate', '3': 'Severe', '4': 'Proliferative DR' },
            governance: {
              dataset_name: 'APTOS 2019',
              source: 'Kaggle',
              url: 'https://www.kaggle.com/competitions/aptos2019-blindness-detection',
              terms_and_restrictions: 'Non-commercial research.',
              population_limitations: 'India clinics.',
            },
            disclaimer: 'Educational use only.',
          }),
        );
      }
      if (url.endsWith('/api/vision/training-status')) {
        return Promise.resolve(
          makeJsonResponse({
            status: 'idle',
            current_epoch: 0,
            total_epochs: 0,
            dataset_available: false,
            dataset_validated: false,
            training_mode: 'cpu_lite',
            stale_without_dataset: false,
            history: [],
          }),
        );
      }
      if (url.endsWith('/api/vision/evaluation')) {
        return Promise.resolve(makeJsonResponse({ status: 'pending', message: 'Pending', disclaimer: 'Educational' }));
      }
      if (url.endsWith('/api/vision/experiments')) {
        return Promise.resolve(makeJsonResponse({ status: 'pending', experiments: [] }));
      }
      return Promise.reject(new Error(`Unexpected URL: ${url}`));
    });

    render(<VisionLabPage />);
    expect(await screen.findByText('Dataset Not Configured')).toBeInTheDocument();

    // Enable Synthetic Demo Mode
    await user.click(screen.getByRole('button', { name: /Enable Synthetic Demo Mode/i }));

    expect(screen.getByText('SYNTHETIC DEMO MODE')).toBeInTheDocument();
    expect(
      screen.getByText(/Synthetic demonstration data – not actual clinical predictions or validated model results\./i),
    ).toBeInTheDocument();
    expect(screen.getByText('3,662 Train · 1,928 Test')).toBeInTheDocument();
    expect(screen.queryByText('Validation Issues')).not.toBeInTheDocument();
    expect(screen.queryByText('Dataset Not Configured')).not.toBeInTheDocument();

    // Retinal Analysis & Grad-CAM tab
    await user.click(screen.getByRole('button', { name: /Retinal Analysis & Grad-CAM/i }));
    expect(
      screen.getByText(/Grad-CAM Demonstration \(Illustrative – Not Actual Model Inference\)/i),
    ).toBeInTheDocument();

    // Evaluation Dashboard tab
    await user.click(screen.getByRole('button', { name: /Evaluation Dashboard/i }));
    expect(
      screen.getByText(/5×5 Test Confusion Matrix \(Rows = Actual, Cols = Predicted\) — Synthetic Demo Data/i),
    ).toBeInTheDocument();
    expect(screen.getByText('0.820')).toBeInTheDocument();
    expect(screen.getByText('0.842')).toBeInTheDocument();

    // Verify no backend mutation endpoints were called
    expect(
      fetchMock.mock.calls.some(([u]) => {
        const url = String(u);
        return (
          url.endsWith('/api/vision/dataset-path') ||
          url.endsWith('/api/vision/train') ||
          url.endsWith('/api/vision/predict')
        );
      }),
    ).toBe(false);

    // Exit Demo Mode restores real backend state
    await user.click(screen.getByRole('button', { name: /Exit Demo Mode/i }));
    await user.click(screen.getByRole('button', { name: /Overview & Dataset/i }));
    expect(await screen.findByText('Dataset Not Configured')).toBeInTheDocument();
    expect(screen.getByText('Blocked / Not Validated')).toBeInTheDocument();
    expect(screen.getByText('Blocked (Cloud Mode)')).toBeInTheDocument();
  });
});
