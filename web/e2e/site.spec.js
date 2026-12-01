import { test, expect } from '@playwright/test';

test('single-page research site, real MuJoCo experiment, live graphs, and published viewers', async ({ page }) => {
  const pageErrors = [];
  page.on('pageerror', error => pageErrors.push(error.message));
  page.on('requestfailed', request => console.log('request failed:', request.url(), request.failure()?.errorText));
  await page.goto('/physics-informed-dmdc/?e2e=1', {waitUntil:'networkidle'});

  await expect(page.getByRole('heading', { level: 1 })).toContainText('Learning the dynamics');
  await expect(page.getByText('STATIC SITE · NO SIGN IN')).toBeVisible();
  await expect(page.locator('header nav')).toHaveCount(0);
  await expect(page.getByRole('link', { name: /Open the live MuJoCo experiment/ })).toBeVisible();
  await expect(page.getByText('Not initialized')).toBeVisible();
  const results = page.locator('#experiment-explorer');
  await expect(results).not.toHaveAttribute('open', '');
  await results.locator('summary').click();
  await page.locator('details.more-research > summary').click();
  const paperFigure = page.getByAltText('Pendulum prediction');
  await expect(paperFigure).toBeVisible();
  await expect.poll(() => paperFigure.evaluate(img => img.complete && img.naturalWidth > 0)).toBe(true);

  await page.getByRole('button', { name: 'Drag', exact: true }).click();
  await expect(page.getByRole('button', { name: /Unmodeled nonlinear drag/ })).toBeVisible();
  await page.getByRole('button', { name: /Unmodeled nonlinear drag/ }).click();
  await expect(page.getByText(/Reliability coverage · drag = 0.5/)).toBeVisible();
  await expect(page.getByText(/pointwise lower confidence diagnostic/)).toBeVisible();

  const lab = page.locator('#laboratory');
  await lab.scrollIntoViewIfNeeded();
  await page.waitForTimeout(250);
  const reference = {reset:[0.0027392337464290863,-0.004604265724722594,-0.009180529521276107,-0.009669447289429419],step:[0.007367022835798408,-0.016571770492006272,0.2399056544784307,-0.5830112690199025]};
  const model = await page.evaluate(async ({reset,step}) => {
    const info = await window.__mujocoTest.simulate('init');
    const seeded = await window.__mujocoTest.simulate('set-state',{state:reset});
    const transition = await window.__mujocoTest.simulate('step',{action:.75});
    return {info,seeded,transition};
  }, reference);
  expect(model.info.integrator).toBe('RK4');
  expect(model.info.timestep).toBe(.02);
  expect(model.info.frame_skip).toBe(2);
  expect(model.info.control_dt).toBe(.04);
  expect(model.info.action_range).toEqual([-3,3]);
  model.transition.state.forEach((value,index)=>expect(value).toBeCloseTo(reference.step[index],11));
  await expect(page.getByTestId('mujoco-config')).toContainText('MuJoCo 3.17.0 WASM');
  const toggle = page.getByTestId('simulation-toggle');
  if ((await toggle.innerText()).includes('Start simulation')) await toggle.click();
  await page.waitForTimeout(550);
  await expect(toggle).toHaveText(/Pause simulation/);
  await expect(page.getByText(/Live MuJoCo InvertedPendulum-v5 · step/)).toBeVisible();
  const liveGraph = page.getByRole('img', { name: 'MuJoCo state over control step · 0.04 s' });
  const graphPoints = liveGraph.locator('polyline').first();
  const initialGraph = await graphPoints.getAttribute('points');
  await expect.poll(() => graphPoints.getAttribute('points')).not.toBe(initialGraph);
  const initialCart = await page.getByTestId('live-angle').textContent();
  const action = page.getByTestId('action-slider');
  await action.focus(); await action.press('ArrowRight');
  await expect(action).toHaveValue('0.05');
  await expect(page.locator('.status')).toContainText(/force 0.05 N/);
  await toggle.click();
  await expect(toggle).toHaveText(/Start simulation/);
  const pausedState = await page.getByTestId('live-step').textContent();
  await page.waitForTimeout(220);
  await expect(page.getByTestId('live-step')).toHaveText(pausedState);
  await page.getByTestId('simulation-reset').click();
  await expect(page.getByTestId('live-step')).toHaveText('step 0');
  await expect(page.getByText(/MuJoCo reset · original Gymnasium seed 0 state/)).toBeVisible();
  expect(initialCart).toContain('cart');

  expect(pageErrors).toEqual([]);
});
