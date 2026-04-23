"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { Canvas } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import { fetchMesh, type MeshData as APIMeshData } from "@/lib/api";

interface MeshData {
  vertices: number[][];
  faces: number[][];
  cam_t: number[];
  focal_length: number;
}

interface MeshViewerProps {
  runId?: string;
  personId?: number;
  frameSeq?: number;
}

function HumanMesh({ data }: { data: MeshData }) {
  const meshRef = useRef<THREE.Mesh>(null);

  const geometry = useMemo(() => {
    const geo = new THREE.BufferGeometry();

    // Vertices
    const positions = new Float32Array(data.vertices.length * 3);
    for (let i = 0; i < data.vertices.length; i++) {
      positions[i * 3] = data.vertices[i][0];
      positions[i * 3 + 1] = -data.vertices[i][1]; // flip Y for Three.js
      positions[i * 3 + 2] = -data.vertices[i][2]; // flip Z
    }
    geo.setAttribute("position", new THREE.BufferAttribute(positions, 3));

    // Faces
    const indices = new Uint32Array(data.faces.length * 3);
    for (let i = 0; i < data.faces.length; i++) {
      indices[i * 3] = data.faces[i][0];
      indices[i * 3 + 1] = data.faces[i][1];
      indices[i * 3 + 2] = data.faces[i][2];
    }
    geo.setIndex(new THREE.BufferAttribute(indices, 1));

    geo.computeVertexNormals();
    geo.center();

    return geo;
  }, [data]);

  // Dispose geometry on unmount or when data changes to prevent GPU memory leaks
  useEffect(() => {
    return () => {
      geometry.dispose();
    };
  }, [geometry]);

  return (
    <mesh ref={meshRef} geometry={geometry}>
      <meshStandardMaterial
        color="#a6bdd7"
        roughness={0.5}
        metalness={0.05}
        side={THREE.DoubleSide}
      />
    </mesh>
  );
}

export function MeshViewer({ runId, personId, frameSeq }: MeshViewerProps) {
  const [meshData, setMeshData] = useState<MeshData | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(false);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(false);

    const loadMesh = async () => {
      try {
        if (runId && personId !== undefined && frameSeq !== undefined) {
          // Fetch from API when session props are provided
          const data: APIMeshData = await fetchMesh(runId, personId, frameSeq);
          if (!cancelled) {
            setMeshData(data);
            setLoading(false);
          }
        } else {
          // No run data — show empty state
          if (!cancelled) {
            setMeshData(null);
            setLoading(false);
          }
        }
      } catch {
        if (!cancelled) {
          setError(true);
          setLoading(false);
        }
      }
    };

    loadMesh();

    return () => {
      cancelled = true;
    };
  }, [runId, personId, frameSeq]);

  if (loading) {
    return (
      <div style={{ height: 500, display: "flex", alignItems: "center", justifyContent: "center", background: "#f0f0ea", borderRadius: 8 }}>
        <p style={{ fontSize: 12, color: "var(--text-muted)" }}>Loading mesh...</p>
      </div>
    );
  }

  if (error || !meshData) {
    return (
      <div style={{ height: "100%", minHeight: 300, display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center", background: "#f0f0ea", borderRadius: 8, gap: 8 }}>
        <p style={{ fontSize: 13, color: "var(--text-muted)", fontWeight: 500 }}>
          {error ? "Failed to load mesh data" : "No 3D mesh available"}
        </p>
        <p style={{ fontSize: 11, color: "var(--text-muted)" }}>
          {error ? "Check the inference run and try again" : "Run analysis to generate 3D body meshes"}
        </p>
      </div>
    );
  }

  return (
    <div style={{ height: "100%", minHeight: 300, borderRadius: 8, overflow: "hidden", position: "relative" }}>
      <Canvas
        camera={{ position: [0, 0, 2.5], fov: 50 }}
        style={{ background: "#f8f8f4" }}
      >
        <ambientLight intensity={0.5} />
        <directionalLight position={[2, 3, 5]} intensity={0.8} />
        <directionalLight position={[-2, 1, 3]} intensity={0.3} />
        <directionalLight position={[0, -2, 2]} intensity={0.15} />
        <HumanMesh data={meshData} />
        <OrbitControls
          enablePan={true}
          enableZoom={true}
          enableRotate={true}
          minDistance={1}
          maxDistance={8}
        />
      </Canvas>
      <div style={{
        position: "absolute", bottom: 10, left: 0, right: 0,
        textAlign: "center", pointerEvents: "none",
      }}>
        <span style={{
          fontSize: 10, color: "var(--text-muted)", background: "rgba(248,248,244,0.8)",
          padding: "3px 10px", borderRadius: 4,
        }}>
          drag to rotate · scroll to zoom · shift+drag to pan
        </span>
      </div>
    </div>
  );
}
