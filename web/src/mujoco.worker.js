import loadMujoco from '@mujoco/mujoco';
import wasmUrl from '@mujoco/mujoco/mujoco.wasm?url&no-inline';

let mujoco;
let model;
let data;
let steps = 0;
const frameSkip = 2;
const maxSteps = 1000;

async function initialize() {
  if (!mujoco) {
    mujoco = await loadMujoco({locateFile: (name) => name.endsWith('.wasm')
      ? wasmAssetUrl
      : name});
  }
  if (!model) {
    const response = await fetch(`${import.meta.env.BASE_URL}assets/inverted_pendulum.xml`);
    if (!response.ok) throw new Error(`MuJoCo model fetch failed (${response.status})`);
    model = mujoco.MjModel.from_xml_string(await response.text());
    data = new mujoco.MjData(model);
  }
  reset();
  return {version:'MuJoCo 3.17.0 WASM', integrator:'RK4', timestep:model.opt.timestep,
    frame_skip:frameSkip, control_dt:model.opt.timestep*frameSkip,
    nq:model.nq,nv:model.nv,nu:model.nu, action_range:Array.from(model.actuator_ctrlrange),
    state_order:['cart position','pole angle','cart velocity','pole angular velocity'],state:state(),steps};
}
function state(){return [...Array.from(data.qpos),...Array.from(data.qvel)];}
function reset(initial=[0.0027392337464290863,-0.004604265724722594,-0.009180529521276107,-0.009669447289429419]){
  data.qpos.set(initial.slice(0,2)); data.qvel.set(initial.slice(2,4)); data.ctrl[0]=0; steps=0;
  mujoco.mj_forward(model,data);
  return {state:state(),steps,terminated:false};
}
self.onmessage=async({data:message})=>{
  try{
    if(message.op==='init') self.postMessage({id:message.id,result:await initialize()});
    else if(message.op==='reset') self.postMessage({id:message.id,result:reset(message.initial)});
    else if(message.op==='set-state'){const result=reset(message.state);self.postMessage({id:message.id,result});}
    else if(message.op==='step'){
      const action=Math.max(-3,Math.min(3,Number(message.action)||0)); data.ctrl[0]=action;
      for(let i=0;i<frameSkip;i++) mujoco.mj_step(model,data);
      steps++; const current=state(); const terminated=!current.every(Number.isFinite)||Math.abs(current[1])>.2;
      self.postMessage({id:message.id,result:{state:current,steps,action,reward:terminated?0:1,terminated,truncated:steps>=maxSteps&&!terminated}});
    }
  }catch(error){self.postMessage({id:message.id,error:error.message||String(error)})}
};
