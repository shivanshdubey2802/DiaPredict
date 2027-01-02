import { afterEach, describe, expect, it, vi } from 'vitest';
import { cleanup, render, screen } from '@testing-library/react';
import { VisionLabPage } from '../VisionLabPage';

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

  it('shows Dataset Not Configured, hides Windows local path & Browse button, and hides stale epoch 5/5 in cloud mode', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation((input) => {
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
    expect(screen.getByText(/Cloud Mode: Dataset Not Configured/i)).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Browse Dataset Folder/i })).not.toBeInTheDocument();
    expect(screen.queryByText(/Epoch 5\/5/i)).not.toBeInTheDocument();
    expect(
      screen.getByText(/Training is blocked because the APTOS 2019 dataset is not configured on this host/i),
    ).toBeInTheDocument();
  });
});
