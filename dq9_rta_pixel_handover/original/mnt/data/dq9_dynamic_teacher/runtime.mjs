// Adapter only: no candidate detector, tracker, or classifier policy.
// Supply ONNX Runtime Web (or another compatible JS runtime) as ort.
export function candidateIds(enc, tableIds) {
  const ids = new Set();
  for (const id of tableIds) {
    const table = enc.main[String(id)];
    if (!table) throw Error(`Unknown encounter table ${id}`);
    for (const r of table.data) {
      if (!r.trapMonster && Number(r.percent)>0 && Number(r.end)>=Number(r.start)) ids.add(Number(r.monsterId));
    }
  }
  return [...ids].sort((a,b)=>a-b);
}
// Each clip is float32 RGB, [3 frames, 3 channels, 24, 24], values 0..1.
const clipLength = 9*24*24;
export async function identify(ort, encoder, matcher, roiClips, ids, teacherClips) {
  if (!ids.length || !roiClips.length || new Set(ids).size !== ids.length) throw Error('Empty/duplicate candidates or ROIs');
  const rows = ids.map(id=>teacherClips.get(id));
  if (rows.some(r=>!r?.length)) throw Error('Missing candidate teachers: do not silently eliminate a species');
  const B=roiClips.length,K=ids.length,V=Math.max(...rows.map(r=>r.length));
  const data=new Float32Array(K*V*clipLength), valid=new Uint8Array(K*V), query=new Float32Array(B*clipLength);
  function copyClip(dst,offset,clip) {
    if (!(clip instanceof Float32Array)||clip.length!==clipLength) throw Error('Expected packed float32 RGB clip');
    dst.set(clip,offset);
  }
  roiClips.forEach((c,i)=>copyClip(query,i*clipLength,c));
  rows.forEach((r,k)=>r.forEach((c,v)=>{copyClip(data,(k*V+v)*clipLength,c);valid[k*V+v]=1;}));
  const q=await encoder.run({roi_frames:new ort.Tensor('float32',query,[B,9,24,24])});
  return matcher.run({query_embedding:q.embedding,teacher_frames:new ort.Tensor('float32',data,[K,V,9,24,24]),teacher_valid:new ort.Tensor('bool',valid,[K,V]),candidate_ids:new ort.Tensor('int64',BigInt64Array.from(ids.map(BigInt)),[K])});
}