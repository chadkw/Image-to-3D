"""Make a web page that shows a GLB from this pipeline. It is one file, works offline and needs only a browser.

python3 p3d/viewer.py final/object.glb [OUT.html]
"""
import base64, sys
from pathlib import Path

PAGE = r'''<!DOCTYPE html><html lang="en"><meta charset="utf-8"><title>3D model</title>
<style>html,body{margin:0;height:100%;overflow:hidden;background:#e9ebee;font:15px system-ui,sans-serif;color:#333}
canvas{width:100%;height:100%;display:block;cursor:grab;touch-action:none}#t{position:fixed;left:16px;bottom:14px}</style>
<canvas id="c"></canvas><div id="t">Loading...</div><script id="d" type="text/plain">@@DATA@@</script><script>
const T=document.getElementById('t'),C=document.getElementById('c');
(async()=>{
const s=atob(document.getElementById('d').textContent),B=new Uint8Array(s.length);for(let i=0;i<s.length;i++)B[i]=s.charCodeAt(i);
const V=new DataView(B.buffer),n=V.getUint32(12,true),J=JSON.parse(new TextDecoder().decode(B.subarray(20,20+n))),o=28+n;
let im;if(J.images){const b=J.bufferViews[J.images[0].bufferView],q=o+(b.byteOffset||0);im=await createImageBitmap(new Blob([B.subarray(q,q+b.byteLength)],{type:J.images[0].mimeType}))}
const G=C.getContext('webgl2',{antialias:true,preserveDrawingBuffer:true});if(!G)throw Error('this browser has 3D graphics (WebGL) switched off');
const P=J.meshes[0].primitives[0],A=P.attributes,size={SCALAR:1,VEC2:2,VEC3:3,VEC4:4},bytes={5121:1,5123:2,5125:4,5126:4};
const get=i=>{const a=J.accessors[i],b=J.bufferViews[a.bufferView];return{a,k:size[a.type],d:B.slice(o+(b.byteOffset||0)+(a.byteOffset||0),o+(b.byteOffset||0)+(a.byteOffset||0)+a.count*size[a.type]*bytes[a.componentType])}};
const pos=get(A.POSITION),X=new Float32Array(pos.d.buffer),idx=get(P.indices),I=idx.a.componentType==5123?new Uint16Array(idx.d.buffer):new Uint32Array(idx.d.buffer);
let N;if(A.NORMAL!==undefined)N=new Float32Array(get(A.NORMAL).d.buffer);else{N=new Float32Array(X.length);for(let f=0;f<I.length;f+=3){
const[a,b,c]=[I[f]*3,I[f+1]*3,I[f+2]*3],u=[0,1,2].map(i=>X[b+i]-X[a+i]),v=[0,1,2].map(i=>X[c+i]-X[a+i]),m=[u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]];
for(const q of[a,b,c])for(let i=0;i<3;i++)N[q+i]+=m[i]}}
const lo=[1e9,1e9,1e9],hi=[-1e9,-1e9,-1e9];for(let i=0;i<X.length;i++){lo[i%3]=Math.min(lo[i%3],X[i]);hi[i%3]=Math.max(hi[i%3],X[i])}
const mid=lo.map((v,i)=>(v+hi[i])/2),R=Math.hypot(...lo.map((v,i)=>hi[i]-v))/2;
const sh=(t,x)=>{const q=G.createShader(t);G.shaderSource(q,x);G.compileShader(q);if(!G.getShaderParameter(q,G.COMPILE_STATUS))throw Error(G.getShaderInfoLog(q));G.attachShader(pr,q)},pr=G.createProgram();
sh(G.VERTEX_SHADER,`#version 300 es
in vec3 p,n;in vec2 w;in vec4 k;uniform vec3 m;uniform float r,z,s;uniform mat3 o;out vec3 N;out vec2 W;out vec4 K;
void main(){vec3 q=o*(p-m)/r;N=o*n;W=w;K=k;float d=z-q.z;gl_Position=vec4(q.x*2.6/s,q.y*2.6,(d-.05)*1.01-.05,d);}`);
sh(G.FRAGMENT_SHADER,`#version 300 es
precision highp float;in vec3 N;in vec2 W;in vec4 K;uniform sampler2D t;uniform bool h;out vec4 c;
void main(){vec3 n=normalize(N);if(!gl_FrontFacing)n=-n;c=vec4((h?texture(t,W).rgb*(.8+.25*max(n.z,0.)):K.rgb*(.4+.6*max(dot(n,normalize(vec3(-.4,.5,.8))),0.))),1);}`);
G.linkProgram(pr);if(!G.getProgramParameter(pr,G.LINK_STATUS))throw Error(G.getProgramInfoLog(pr));G.useProgram(pr);
const at=(name,d,k,ty,no)=>{const l=G.getAttribLocation(pr,name);if(l<0)return;G.bindBuffer(G.ARRAY_BUFFER,G.createBuffer());G.bufferData(G.ARRAY_BUFFER,d,G.STATIC_DRAW);G.enableVertexAttribArray(l);G.vertexAttribPointer(l,k,ty,no,0,0)};
at('p',X,3,G.FLOAT,false);at('n',N,3,G.FLOAT,false);G.vertexAttrib4f(G.getAttribLocation(pr,'k'),.75,.75,.75,1);
if(A.COLOR_0!==undefined){const c=get(A.COLOR_0);at('k',c.d,c.k,c.a.componentType,true)}
const has=A.TEXCOORD_0!==undefined&&J.images;
if(has){at('w',get(A.TEXCOORD_0).d,2,G.FLOAT,false);
if(im.width>G.getParameter(G.MAX_TEXTURE_SIZE))throw Error('the picture is too large for this graphics card');
G.bindTexture(G.TEXTURE_2D,G.createTexture());G.texImage2D(G.TEXTURE_2D,0,G.RGBA,G.RGBA,G.UNSIGNED_BYTE,im);
for(const[k,v]of[[G.TEXTURE_MIN_FILTER,G.LINEAR],[G.TEXTURE_MAG_FILTER,G.LINEAR],[G.TEXTURE_WRAP_S,G.CLAMP_TO_EDGE],[G.TEXTURE_WRAP_T,G.CLAMP_TO_EDGE]])G.texParameteri(G.TEXTURE_2D,k,v)}
G.bindBuffer(G.ELEMENT_ARRAY_BUFFER,G.createBuffer());G.bufferData(G.ELEMENT_ARRAY_BUFFER,I,G.STATIC_DRAW);G.enable(G.DEPTH_TEST);G.clearColor(.914,.922,.933,1);
const u=x=>G.getUniformLocation(pr,x);let a=.7,e=.45,z=3.6;
let due=0;const draw=()=>{due=due||requestAnimationFrame(paint)},paint=()=>{due=0;const q=devicePixelRatio||1;const w=Math.round(C.clientWidth*q),h=Math.round(C.clientHeight*q);if(C.width!=w||C.height!=h){C.width=w;C.height=h}G.viewport(0,0,C.width,C.height);G.clear(G.COLOR_BUFFER_BIT|G.DEPTH_BUFFER_BIT);
const[c,s,x,y]=[Math.cos(a),Math.sin(a),Math.cos(e),Math.sin(e)];G.uniformMatrix3fv(u('o'),false,[c,s*y,-s*x,0,x,y,s,-c*y,c*x]);
G.uniform3fv(u('m'),mid);G.uniform1f(u('r'),R);G.uniform1f(u('z'),z);G.uniform1f(u('s'),C.width/C.height);G.uniform1i(u('h'),has?1:0);G.drawElements(G.TRIANGLES,I.length,idx.a.componentType,0)};
C.onpointerdown=v=>C.setPointerCapture(v.pointerId);C.onpointermove=v=>{if(v.buttons){a+=v.movementX*.008;e=Math.max(-1.57,Math.min(1.57,e+v.movementY*.008));draw()}};
C.addEventListener('wheel',v=>{v.preventDefault();z=Math.max(1.3,Math.min(12,z*Math.exp(v.deltaY*.001)));draw()},{passive:false});onresize=draw;draw();
T.textContent='Drag to turn, scroll to zoom'})().catch(x=>T.textContent='Could not show the model: '+x.message);
</script></html>'''


def main():
    src = Path(sys.argv[1]); out = Path(sys.argv[2]) if len(sys.argv) > 2 else src.with_name(src.stem + "_view.html")
    out.write_text(PAGE.replace("@@DATA@@", base64.b64encode(src.read_bytes()).decode()))
    print(f"Open in a browser: {out.resolve()}")


main()
