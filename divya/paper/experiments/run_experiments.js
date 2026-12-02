const { chromium } = require('playwright');
const fs = require('fs');
const path = require('path');
// Usage (serve divya/web on port 8766 first):  node run_experiments.js e1|e2|e3|e4
// Set HEADED=1 to use your real GPU (a visible browser window); default uses the SwiftShader software device.
const HEADED = !!process.env.HEADED;
(async()=>{
 const b = await chromium.launch(HEADED ? { headless: false, args: ['--enable-unsafe-webgpu'] }
   : { args: ['--enable-unsafe-webgpu','--use-angle=vulkan','--enable-features=Vulkan','--disable-vulkan-surface','--ignore-gpu-blocklist'] });
 const p = await b.newPage();
 p.on('console', m => { if (m.text().startsWith('PROG')) console.log(m.text()); });
 await p.goto('http://localhost:8766/404');
 const which = process.argv[2];
 const r = await p.evaluate(async (which)=>{
   const G = await import('/js/gpu.js'); const Sc = await import('/js/scenarios.js');
   const gpu = await G.initGPU(); const d = gpu.device;
   await G.preparePipeline(d,'tiled',256); await G.preparePipeline(d,'bh',256);
   const done = () => d.queue.onSubmittedWorkDone();
   const step = async (s, k, steps=1, timed=false) => { const e=d.createCommandEncoder(); s.encode(e,k,256,steps,timed); const t0=performance.now(); d.queue.submit([e.finish()]); if (timed) s.afterSubmit(steps); await done(); return (performance.now()-t0)/steps; };
   const cmp = (ex, ap, n) => { const err=new Float64Array(n); for(let i=0;i<n;i++){const k=i*4; const m=Math.hypot(ex[k],ex[k+1],ex[k+2])||1e-30; err[i]=Math.hypot(ap[k]-ex[k],ap[k+1]-ex[k+1],ap[k+2]-ex[k+2])/m;} err.sort(); return {median:err[n>>1], p99:err[Math.floor(n*.99)], max:err[n-1]}; };
   const readU32 = async (buf, bytes) => { const t=d.createBuffer({size:bytes,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST}); const e=d.createCommandEncoder(); e.copyBufferToBuffer(buf,0,t,0,bytes); d.queue.submit([e.finish()]); await t.mapAsync(GPUMapMode.READ); const v=new Uint32Array(t.getMappedRange().slice(0)); t.destroy(); return v; };
   const out = {};
   if (which === 'e1') {   // accuracy vs theta, N = 16384
     out.e1 = [];
     for (const scn of ['spiral','collision','plummer']) {
       const n = 16384, sc = Sc.makeScenario(scn, n, 11), s = new G.GpuSim(gpu, n); s.upload(sc.pos, sc.vel);
       s.setParams({dt:0, eps:0.08}); await step(s,'tiled'); const ex = await s.readAcc();
       for (const th of [0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0]) {
         s.setParams({dt:0, eps:0.08, theta:th}); await step(s,'bh',1,true); await new Promise(r=>setTimeout(r,150));
         const ap = await s.readAcc(); out.e1.push({scn, n, theta:th, ...cmp(ex,ap,n), ipb: s.bh.interactions/n});
         console.log('PROG e1', scn, th);
       }
       s.destroy();
     }
   }
   if (which === 'e2') {   // interactions/body + tree height vs N, theta 0.6
     out.e2 = [];
     for (const scn of ['spiral','plummer']) for (const n of [1024,2048,4096,8192,16384,32768,65536,131072]) {
       const sc = Sc.makeScenario(scn, n, 5), s = new G.GpuSim(gpu, n); s.upload(sc.pos, sc.vel);
       s.setParams({dt:0, eps:0.08, theta:0.6}); await step(s,'bh',1,true); await new Promise(r=>setTimeout(r,150));
       const ready = await readU32(s.bh.ready, 4);
       out.e2.push({scn, n, ipb: s.bh.interactions/n, height: ready[0], bound: s.bh.height, sortDispatches: s.bh.sortPlan.length+1});
       console.log('PROG e2', scn, n); s.destroy();
     }
   }
   if (which === 'e3') {   // energy conservation, Plummer N=4096, 400 steps
     const n = 4096, eps = 0.08, dt = 0.005; out.e3 = {};
     const energy = (pos, vel) => { let K=0,U=0; for(let i=0;i<n;i++){const a=i*4; K+=0.5*pos[a+3]*(vel[a]**2+vel[a+1]**2+vel[a+2]**2); for(let j=i+1;j<n;j++){const c=j*4; const dx=pos[a]-pos[c],dy=pos[a+1]-pos[c+1],dz=pos[a+2]-pos[c+2]; U-=pos[a+3]*pos[c+3]/Math.sqrt(dx*dx+dy*dy+dz*dz+eps*eps);} } return K+U; };
     for (const k of ['tiled','bh']) {
       const sc = Sc.makeScenario('plummer', n, 21), s = new G.GpuSim(gpu, n); s.upload(sc.pos, sc.vel);
       s.setParams({dt, eps, theta:0.6}); const E0 = energy(sc.pos, sc.vel); const series=[[0,0]];
       for (let blk=1; blk<=8; blk++) { await step(s,k,50); const st = await s.readback(); series.push([blk*50, (energy(st.pos, st.vel)-E0)/Math.abs(E0)]); console.log('PROG e3',k,blk); }
       out.e3[k] = {E0, series}; s.destroy();
     }
   }
   if (which === 'e4') {   // timing on the reference (software) device
     out.e4 = [];
     for (const n of [1024,2048,4096,8192,16384,32768,65536]) {
       const sc = Sc.makeScenario('spiral', n, 3), s = new G.GpuSim(gpu, n); s.upload(sc.pos, sc.vel); s.setParams({dt:0, eps:0.08, theta:0.6});
       const row = {n};
       await step(s,'bh',1,true); await new Promise(r=>setTimeout(r,100)); await step(s,'bh',1,true); await new Promise(r=>setTimeout(r,200));
       row.bh = s.gpuMs; row.phases = s.bh.phaseMs;
       s.gpuMs = null; await step(s,'tiled',1,true); await new Promise(r=>setTimeout(r,200)); row.tiled = s.gpuMs;
       if (n <= 16384) { s.gpuMs=null; await step(s,'naive',1,true); await new Promise(r=>setTimeout(r,200)); row.naive = s.gpuMs; }
       out.e4.push(row); console.log('PROG e4', n, JSON.stringify(row)); s.destroy();
     }
     out.adapter = gpu.name;
   }
   if (which === 'e5') {   // ablation: offset-corrected vs classic acceptance criterion, N = 16384
     out.e5 = [];
     for (const scn of ['spiral','collision','plummer']) {
       const n = 16384, sc = Sc.makeScenario(scn, n, 11), s = new G.GpuSim(gpu, n); s.upload(sc.pos, sc.vel);
       s.setParams({dt:0, eps:0.08}); await step(s,'tiled'); const ex = await s.readAcc();
       for (const mac of [0, 1]) for (const th of [0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0]) {
         s.setParams({dt:0, eps:0.08, theta:th, mac}); await step(s,'bh',1,true); await new Promise(r=>setTimeout(r,150));
         const ap = await s.readAcc(); out.e5.push({scn, n, mac, theta:th, ...cmp(ex,ap,n), ipb: s.bh.interactions/n});
         console.log('PROG e5', scn, mac, th);
       }
       s.destroy();
     }
   }
   if (which === 'e6') {   // ablation: Morton-ordered vs randomly ordered traversal threads
     out.e6 = [];
     for (const scn of ['spiral','plummer']) for (const n of [8192,16384,32768,65536]) {
       const sc = Sc.makeScenario(scn, n, 5), s = new G.GpuSim(gpu, n); s.upload(sc.pos, sc.vel); s.setParams({dt:0, eps:0.08, theta:0.6});
       const row = {scn, n};
       for (const rnd of [false, true]) {
         s.bh = null; await step(s,'bh',1,false); s.bh.randomOrder = rnd;
         const t = [];
         for (let k=0;k<3;k++){ await step(s,'bh',1,true); await new Promise(r=>setTimeout(r,250)); t.push(s.bh.phaseMs[5]); }
         row[rnd ? 'random' : 'morton'] = Math.min(...t);
       }
       out.e6.push(row); console.log('PROG e6', JSON.stringify(row)); s.destroy();
     }
   }
   return out;
 }, which);
 fs.writeFileSync(path.join(__dirname, '..', 'data', `res_${which}.json`), JSON.stringify(r, null, 1)); console.log('saved', which);
 await b.close();})();
