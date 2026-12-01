import { test, expect } from '@playwright/test';

test('single-page research site, live Pendulum worker, controls, and published viewers', async ({ page }) => {
  const pageErrors = [];
  page.on('pageerror', error => pageErrors.push(error.message));
  page.on('requestfailed', request => console.log('request failed:', request.url(), request.failure()?.errorText));
  await page.goto('/');

  await expect(page.getByRole('heading', { level: 1 })).toContainText('Learning the dynamics');
  await expect(page.getByText('STATIC SITE · NO SIGN IN')).toBeVisible();
  await expect(page.locator('header nav')).toHaveCount(0);
  await expect(page.getByRole('heading', { name: 'Research, with context.' })).toBeVisible();
  const paperFigure = page.getByAltText('Pendulum prediction');
  await expect(paperFigure).toBeVisible();
  await expect.poll(() => paperFigure.evaluate(img => img.complete && img.naturalWidth > 0)).toBe(true);
  await expect(page.getByText('Not initialized')).toBeVisible();

  await page.getByRole('button', { name: 'Drag', exact: true }).click();
  await expect(page.getByRole('button', { name: /Unmodeled nonlinear drag/ })).toBeVisible();
  await page.getByRole('button', { name: /Unmodeled nonlinear drag/ }).click();
  await expect(page.getByText(/Reliability coverage · drag = 0.5/)).toBeVisible();
  await expect(page.getByText(/pointwise lower confidence diagnostic/)).toBeVisible();

  const lab = page.locator('#laboratory');
  await lab.scrollIntoViewIfNeeded();
  await page.waitForTimeout(300);
  const toggle = page.getByTestId('simulation-toggle');
  if ((await toggle.innerText()).includes('Start simulation')) await toggle.click();
  await page.waitForTimeout(500);
  await expect(toggle).toHaveText(/Pause simulation/);
  const angle = page.getByTestId('live-angle');
  await expect.poll(async () => Number((await angle.textContent()).match(/-?\d+\.\d+/)?.[0]), { timeout: 180_000 }).not.toBe(0.7);
  await expect(page.getByText(/Live simulation · step/)).toBeVisible();
  const liveGraph = page.getByRole('img', { name: 'state over live step' });
  const graphPoints = liveGraph.locator('polyline').first();
  const initialGraph = await graphPoints.getAttribute('points');
  await expect.poll(() => graphPoints.getAttribute('points')).not.toBe(initialGraph);

  const torque = page.getByTestId('torque-slider');
  await torque.focus();
  await torque.press('ArrowRight');
  await expect(torque).toHaveValue('0.05');
  await expect(page.locator('.status')).toContainText(/torque 0.05/);

  await toggle.click();
  await expect(toggle).toHaveText(/Start simulation/);
  await expect(page.getByText(/Paused · state retained/)).toBeVisible();
  const pausedState = await page.getByTestId('live-step').textContent();
  await page.waitForTimeout(300);
  await expect(page.getByTestId('live-step')).toHaveText(pausedState);

  const stage = page.getByTestId('pendulum-stage');
  const box = await stage.boundingBox();
  const beforeDrag = await angle.textContent();
  await page.mouse.move(box.x + box.width * 0.5, box.y + box.height * 0.25);
  await page.mouse.down();
  await page.mouse.move(box.x + box.width * 0.8, box.y + box.height * 0.45);
  await page.mouse.up();
  await expect(angle).not.toHaveText(beforeDrag);

  await page.getByTestId('simulation-reset').click();
  await expect(page.getByTestId('live-step')).toHaveText('step 0');
  await expect(page.getByText('Simulation reset · ready to run')).toBeVisible();
  await toggle.click();
  await expect(toggle).toHaveText(/Pause simulation/);
  await expect(page.getByText(/Live simulation · step/)).toBeVisible();
  await toggle.click();

  await page.getByTestId('fit-pilot').click();
  await expect(page.getByText(/NEW BROWSER EXPERIMENT/)).toBeVisible();
  await expect(page.getByRole('heading', { name: 'New browser-fitted structured model' })).toBeVisible({ timeout: 240_000 });
  await expect(page.getByText(/acceleration fit RMSE/)).toBeVisible();
  await expect(page.getByText(/Browser worker ready · result computed in this session/)).toBeVisible();
  expect(pageErrors).toEqual([]);
});
