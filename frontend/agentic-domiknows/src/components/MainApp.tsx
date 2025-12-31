'use client';

import { useState, useEffect, useRef } from 'react';
import ChatInterface from '@/components/ChatInterface';
import ProcessMonitor from '@/components/ProcessMonitor';
import GraphVisualization from '@/components/GraphVisualization';
import HumanReviewInterface from '@/components/HumanReviewInterface';
import SensorsWorkflow from '@/components/SensorsWorkflow';
import FinalFeedbackPage from '@/components/FinalFeedbackPage';
import { apiFetch } from '@/utils/apiClient';
import { useOptimisticProgress } from '@/hooks/useOptimisticProgress';
import { parseDomiKnowsCode, createFallbackGraph, type GraphResult } from '@/utils/graphParser';
import { API_ENDPOINTS } from '@/config/api';

interface ProcessUpdate {
  step: string;
  message: string;
  timestamp: string;
}

interface BuildState {
  Task_ID: string;
  Task_definition: string;
  graph_rag_examples: string[];
  graph_max_attempts: number;
  graph_attempt: number;
  graph_code_draft: string[];
  graph_visual_tools?: { [key: string]: any };
  graph_review_notes: string[];
  graph_reviewer_agent_approved: boolean;
  graph_exe_notes: string[];
  graph_exe_agent_approved: boolean;
  graph_human_approved: boolean;
  graph_human_notes: string;
  sensor_attempt: number;
  sensor_codes: string[];
  sensor_human_changed: boolean;
  // Persist sensor approval across tabs/refresh within the current session (frontend-only)
  sensor_human_approved?: boolean;
  entire_sensor_codes: string[];
  sensor_code_outputs: string[];
  sensor_rag_examples: string[];
  property_human_text: string;
  final_code_text: string;
}

interface TaskStatus {
  task_id: string;
  status: string; // "processing", "waiting_human", "completed", "failed"
  build_state: BuildState;
  updates: ProcessUpdate[];
  result?: GraphResult;
}

interface MainAppProps {
  onLogout?: () => void;
}

export default function MainApp({ onLogout }: MainAppProps) {
  const [buildState, setBuildState] = useState<BuildState | null>(null);
  const [isProcessing, setIsProcessing] = useState(false);
  const [isWaitingForApprovalUpdate, setIsWaitingForApprovalUpdate] = useState(false);
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<'graph' | 'sensors' | 'final'>('graph');
  // Track whether the Sensors step was approved (to gate the Final tab)
  const [sensorApprovedSession, setSensorApprovedSession] = useState(false);
  const humanReviewRef = useRef<HTMLDivElement>(null);

  // Debug buildState changes - only log when received
  useEffect(() => {
    if (buildState) {
      console.log('📥 === BUILDSTATE RECEIVED BY FRONTEND ===');
      console.log('� Full BuildState object:', buildState);
    }
  }, [buildState]);

  // Generate optimistic progress updates from BuildState changes
  const progressUpdates = useOptimisticProgress(buildState, isProcessing);

  // Get session info on mount
  useEffect(() => {
    const getSession = async () => {
      try {
        const response = await apiFetch(API_ENDPOINTS.whoami);
        const data = await response.json();
        setSessionId(data.session_id);
      } catch (error) {
        console.error('Error getting session:', error);
      }
    };
    getSession();
  }, []);

  // Listen for buildstate updates that may be dispatched by subcomponents (e.g. SensorsWorkflow)
  useEffect(() => {
    const handler = (e: Event) => {
      try {
        const ev = e as CustomEvent;
        if (ev?.detail) {
          console.log('📣 buildstate-updated event received');
          setBuildState(ev.detail as BuildState);
        }
      } catch (err) {
        // ignore
      }
    };
    window.addEventListener('buildstate-updated', handler as EventListener);
    return () => window.removeEventListener('buildstate-updated', handler as EventListener);
  }, []);

  // Rehydrate sensors approval flag from sessionStorage (so Final tab stays enabled after refresh)
  useEffect(() => {
    try {
      if (!buildState?.Task_ID) {
        setSensorApprovedSession(false);
        return;
      }
      const key = `sensors_approved_${buildState.Task_ID}`;
      const val = sessionStorage.getItem(key);
      setSensorApprovedSession(val === 'true');
    } catch {
      // ignore storage errors
    }
  }, [buildState?.Task_ID]);

  const handleSubmitPrompt = async (prompt: string) => {
    setIsProcessing(true);
    setBuildState(null);

    try {
      // Step 1: Initialize the graph with task description
      const initResponse = await apiFetch(API_ENDPOINTS.initializeGraph(prompt), {
        method: 'GET',
      });

      if (!initResponse.ok) {
        const errorText = await initResponse.text();
        console.error('❌ Server error during init:', errorText);
        
        if (initResponse.status === 500) {
          const mockState: BuildState = {
            Task_ID: 'mock_task',
            Task_definition: prompt,
            graph_rag_examples: [],
            graph_max_attempts: 3,
            graph_attempt: 0,
            graph_code_draft: [],
            graph_visual_tools: {},
            graph_review_notes: [],
            graph_reviewer_agent_approved: false,
            graph_exe_notes: [],
            graph_exe_agent_approved: false,
            graph_human_approved: false,
            graph_human_notes: "",
            sensor_attempt: 0,
            sensor_codes: [],
            sensor_human_changed: false,
            entire_sensor_codes: [],
            sensor_code_outputs: [],
            sensor_rag_examples: [],
            property_human_text: '',
            final_code_text: ''
          };
          setBuildState(mockState);
          setIsProcessing(false);
          return;
        }
        
        throw new Error(`HTTP error! status: ${initResponse.status}`);
      }

      let currentState = await initResponse.json();
      setBuildState(currentState);

      // Step 2: Polling loop - keep calling continue-graph until both approvals are true
      let maxIterations = 20;
      let iterations = 0;

      while (iterations < maxIterations) {
        const bothApproved = currentState.graph_reviewer_agent_approved && currentState.graph_exe_agent_approved;
        
        if (bothApproved) {
          break;
        }

        if (currentState.graph_attempt >= currentState.graph_max_attempts) {
          break;
        }

        await new Promise(resolve => setTimeout(resolve, 1500));

        try {
          console.log('� === SENDING BUILDSTATE TO BACKEND ===');
          console.log('📤 BuildState being sent:', currentState);
          
          const stepResponse = await apiFetch(API_ENDPOINTS.continueGraph, {
            method: 'POST',
            headers: {
              'Content-Type': 'application/json',
            },
            body: JSON.stringify(currentState),
          });

          if (!stepResponse.ok) {
            const errorText = await stepResponse.text();
            console.error('❌ Server error during step:', errorText);
            break;
          }

          const newState = await stepResponse.json();
          currentState = newState;
          setBuildState(newState);
          
        } catch (stepError) {
          console.error('❌ Error during continue-graph:', stepError);
          break;
        }

        iterations++;
      }

      setIsProcessing(false);

    } catch (error) {
      console.error('❌ Error submitting prompt:', error);
      
      // Create a fallback state for demonstration
      const fallbackState: BuildState = {
        Task_ID: 'demo_task',
        Task_definition: prompt,
        graph_rag_examples: ["example1.py", "example2.py"],
        graph_max_attempts: 3,
        graph_attempt: 1,
        graph_code_draft: [`# Generated code for: ${prompt}\nfrom domiknows.graph import Graph\ngraph = Graph('demo_graph')`],
        graph_visual_tools: {},
        graph_review_notes: ["Initial code structure looks good"],
        graph_reviewer_agent_approved: true,
        graph_exe_notes: ["Code syntax is valid"],
        graph_exe_agent_approved: true,
        graph_human_approved: false,
        graph_human_notes: "",
        sensor_attempt: 0,
        sensor_codes: [],
        sensor_human_changed: false,
        entire_sensor_codes: [],
        sensor_code_outputs: [],
        sensor_rag_examples: [],
        property_human_text: '',
        final_code_text: ''
      };
      
      setBuildState(fallbackState);
      setIsProcessing(false);
    }
  };

  const handleHumanApproval = async (approved: boolean, notes: string) => {
    if (!buildState) return;

    setIsProcessing(true);
    
    try {
      // Update the build state with human decision
      // If user clicks reject with suggestions, we restart the cycle
      // If user clicks approve (even with notes), we mark as approved
      const updatedState = {
        ...buildState,
        graph_human_approved: approved,
        graph_human_notes: notes
      };

      console.log('📝 === SENDING BUILDSTATE TO BACKEND (Human Approval) ===');
      console.log('📝 BuildState being sent:', updatedState);
      console.log('📝 graph_human_approved:', updatedState.graph_human_approved);

      // Set waiting state if approved - useEffect will auto-switch tabs when backend responds
      if (approved) {
        console.log('⏳ Setting isWaitingForApprovalUpdate = true, will auto-switch tabs when state updates');
        setIsWaitingForApprovalUpdate(true);
        // Immediately update local state and switch tabs to show loading state
        setBuildState(updatedState);
        setActiveTab('sensors');
      }

      const response = await apiFetch(API_ENDPOINTS.continueGraph, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify(updatedState),
      });

      if (!response.ok) {
        const errorText = await response.text();
        console.error('❌ Server error during human approval:', errorText);
        
        // If there's an error, just update the local state
        setBuildState(updatedState);
        setIsProcessing(false);
        setIsWaitingForApprovalUpdate(false);
        return;
      }

      let newState = await response.json();
      console.log('📥 ========================================');
      console.log('📥 RECEIVED STATE FROM BACKEND:');
      console.log('📥 graph_human_approved:', newState.graph_human_approved);
      console.log('📥 graph_reviewer_agent_approved:', newState.graph_reviewer_agent_approved);
      console.log('📥 graph_exe_agent_approved:', newState.graph_exe_agent_approved);
      console.log('📥 sensor_codes length:', newState.sensor_codes?.length || 0);
      console.log('📥 graph_attempt:', newState.graph_attempt);
      console.log('📥 ========================================');
      
      // CRITICAL: If backend didn't preserve graph_human_approved, force it
      if (approved && !newState.graph_human_approved) {
        console.error('❌ BACKEND BUG: Backend did not preserve graph_human_approved!');
        console.error('❌ Forcing graph_human_approved = true in local state');
        newState = {
          ...newState,
          graph_human_approved: true,
          graph_human_notes: notes
        };
      }
      
      setBuildState(newState);  // This triggers useEffect which will switch tabs if approved
      
      // If human approved (regardless of backend state), continue the workflow
      if (approved) {
        console.log('✅ User approved - checking backend state...');
        console.log('📊 Backend graph_human_approved:', newState.graph_human_approved);
        
        if (!newState.graph_human_approved) {
          console.warn('⚠️ WARNING: Backend did not set graph_human_approved to true!');
          console.warn('⚠️ This might cause issues. Current backend state:', newState);
        }
        
        // First, trigger one more continue to move past the sensor_agent_node interrupt
        try {
          console.log('🚀 Triggering sensor generation...');
          const sensorTriggerResponse = await apiFetch(API_ENDPOINTS.continueGraph, {
            method: 'POST',
            headers: {
              'Content-Type': 'application/json',
            },
            body: JSON.stringify(newState),
          });

          if (sensorTriggerResponse.ok) {
            const sensorState = await sensorTriggerResponse.json();
            console.log('📥 After sensor trigger - sensor_codes:', sensorState.sensor_codes?.length || 0);
            newState = sensorState;
            setBuildState(sensorState);
          }
        } catch (err) {
          console.error('❌ Error triggering sensor generation:', err);
        }
        
        // Now poll for sensor code completion
        console.log('✅ Starting sensor code polling...');
        console.log('📊 Initial state sensor_codes:', newState.sensor_codes);
        let pollAttempts = 0;
        const maxPollAttempts = 30; // Poll for up to 30 attempts (45 seconds with 1.5s delay)
        
        while (pollAttempts < maxPollAttempts) {
          // Check if sensor codes have been generated
          if (newState.sensor_codes && newState.sensor_codes.length > 0) {
            console.log('✅ Sensor codes received!', newState.sensor_codes);
            break;
          }
          
          console.log(`🔄 Polling attempt ${pollAttempts + 1}/${maxPollAttempts} - sensor_codes: ${newState.sensor_codes?.length || 0} items`);
          
          // Wait before next poll
          await new Promise(resolve => setTimeout(resolve, 1500));
          
          try {
            console.log(`📤 Sending poll request...`);
            
            const pollResponse = await apiFetch(API_ENDPOINTS.continueGraph, {
              method: 'POST',
              headers: {
                'Content-Type': 'application/json',
              },
              body: JSON.stringify(newState),
            });

            if (pollResponse.ok) {
              const updatedState = await pollResponse.json();
              console.log('📥 Received updated state. sensor_codes:', updatedState.sensor_codes?.length || 0, 'items');
              console.log('📥 Full sensor_codes:', updatedState.sensor_codes);
              newState = updatedState;
              setBuildState(updatedState);
            } else {
              console.error('❌ Poll response not OK:', pollResponse.status);
            }
          } catch (pollError) {
            console.error('❌ Error polling for sensor codes:', pollError);
          }
          
          pollAttempts++;
        }
        
        if (pollAttempts >= maxPollAttempts && (!newState.sensor_codes || newState.sensor_codes.length === 0)) {
          console.warn('⚠️ Sensor code generation timed out after polling');
          console.warn('⚠️ Final state:', newState);
        } else if (newState.sensor_codes && newState.sensor_codes.length > 0) {
          console.log('🎉 SUCCESS! Sensor codes loaded:', newState.sensor_codes.length, 'versions');
        }
      }
      
      setIsProcessing(false);
      
      // If human rejected with suggestions, restart the AI review cycle
      if (!approved && notes && notes.trim() !== '') {
        let currentState = newState;
        let maxIterations = 20;
        let iterations = 0;

        while (iterations < maxIterations) {
          const bothApproved = currentState.graph_reviewer_agent_approved && currentState.graph_exe_agent_approved;
          
          if (bothApproved) {
            break;
          }

          if (currentState.graph_attempt >= currentState.graph_max_attempts) {
            break;
          }

          await new Promise(resolve => setTimeout(resolve, 1500));

          try {
            console.log('🔄 === SENDING BUILDSTATE TO BACKEND (Post-rejection iteration) ===');
            console.log('📤 BuildState being sent:', currentState);
            
            const stepResponse = await apiFetch(API_ENDPOINTS.continueGraph, {
              method: 'POST',
              headers: {
                'Content-Type': 'application/json',
              },
              body: JSON.stringify(currentState),
            });

            if (!stepResponse.ok) {
              console.error('❌ Server error during post-rejection step');
              break;
            }

            const stepNewState = await stepResponse.json();
            currentState = stepNewState;
            setBuildState(stepNewState);
            
          } catch (stepError) {
            console.error('❌ Error during post-rejection continue-graph:', stepError);
            break;
          }

          iterations++;
        }
      }
      
      setIsProcessing(false);
    } catch (error) {
      console.error('❌ Error processing human approval:', error);
      
      // Fallback: just update the local state
      const updatedState = {
        ...buildState,
        graph_human_approved: approved,
        graph_human_notes: notes
      };
      setBuildState(updatedState);
      setIsProcessing(false);
      setIsWaitingForApprovalUpdate(false);
    }
  };

  const handleSensorApproval = () => {
    console.log('🎉 Sensor approved! Switching to final tab...');
    // Lift the gate immediately in this session
    setSensorApprovedSession(true);
    setActiveTab('final');
  };

  const handleLogout = async () => {
    try {
      await apiFetch(API_ENDPOINTS.logout, {
        method: 'POST',
      });
    } catch (error) {
      console.error('Error logging out:', error);
    } finally {
      // Clear token and notify parent
      localStorage.removeItem('authToken');
      if (onLogout) {
        onLogout();
      } else {
        window.location.reload();
      }
    }
  };

  const showHumanReview = buildState && !buildState.graph_human_approved && !isProcessing && !isWaitingForApprovalUpdate &&
                         (buildState.graph_reviewer_agent_approved && buildState.graph_exe_agent_approved ||
                          buildState.graph_attempt >= buildState.graph_max_attempts);
  
  console.log('🔍 showHumanReview decision:', {
    hasState: !!buildState,
    graph_human_approved: buildState?.graph_human_approved,
    isProcessing,
    isWaitingForApprovalUpdate,
    graph_reviewer_agent_approved: buildState?.graph_reviewer_agent_approved,
    graph_exe_agent_approved: buildState?.graph_exe_agent_approved,
    showHumanReview
  });
  
  // Auto-scroll to human review interface when it becomes visible
  useEffect(() => {
    if (showHumanReview && humanReviewRef.current) {
      setTimeout(() => {
        humanReviewRef.current?.scrollIntoView({ 
          behavior: 'smooth', 
          block: 'center' 
        });
      }, 500);
    }
  }, [showHumanReview]);

  // Auto-switch to sensors tab when graph_human_approved becomes true
  useEffect(() => {
    if (isWaitingForApprovalUpdate && buildState && buildState.graph_human_approved) {
      console.log('✅ State updated with graph_human_approved: true - switching to sensors tab');
      setIsWaitingForApprovalUpdate(false);
      setActiveTab('sensors');
    }
  }, [buildState, isWaitingForApprovalUpdate]);
  
  // Only show final result when human has approved AND both agents approved
  const showResult = buildState && buildState.graph_human_approved && 
                     buildState.graph_reviewer_agent_approved && buildState.graph_exe_agent_approved;
  
  // Show intermediate results when both agents approved but human hasn't reviewed yet
  const showIntermediateResult = buildState && 
                                buildState.graph_reviewer_agent_approved && buildState.graph_exe_agent_approved &&
                                !buildState.graph_human_approved;
                                
  const hasActiveTask = buildState !== null;

  // Parse DomiKnows code to generate graph visualization
  const generateGraphResult = (code: string): GraphResult | null => {
    if (!code || code.trim().length === 0) {
      return null;
    }
    
    try {
      const result = parseDomiKnowsCode(code);
      
      // If parsing resulted in no nodes, return fallback
      if (result.nodes.length === 0) {
        const fallback = createFallbackGraph(code);
        return fallback;
      }
      
      return result;
    } catch (error) {
      console.error('❌ Error parsing graph code:', error);
      const fallback = createFallbackGraph(code);
      return fallback;
    }
  };

  // Generate graph from the latest code draft (updates on every iteration)
  const graphResult = buildState?.graph_code_draft && buildState.graph_code_draft.length > 0
    ? generateGraphResult(buildState.graph_code_draft[buildState.graph_code_draft.length - 1])
    : null;
  
  // Show graph whenever we have code, not just on final approval
  const showGraph = buildState && buildState.graph_code_draft.length > 0 && graphResult;

  // Determine if the Final tab should be enabled (requires Sensors approval)
  const isFinalTabEnabled = !!(buildState?.sensor_human_approved || sensorApprovedSession);

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-50 via-white to-blue-50">
      {/* Header */}
      <div className="bg-white border-b border-gray-200">
        <div className="container mx-auto px-4 py-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center space-x-6">
              <h1 className="text-2xl font-bold bg-gradient-to-r from-blue-600 to-indigo-600 bg-clip-text text-transparent">
                Agentic DomiKnows
              </h1>
              
              {/* Tab Navigation - Show only when human has approved */}
              {buildState && buildState.graph_human_approved && (
                <div className="flex space-x-2 bg-gray-100 p-1 rounded-lg">
                  <button
                    onClick={() => setActiveTab('graph')}
                    className={`px-4 py-2 rounded-md text-sm font-medium transition-all ${
                      activeTab === 'graph'
                        ? 'bg-white text-blue-600 shadow-sm'
                        : 'text-gray-600 hover:text-gray-900'
                    }`}
                  >
                    📊 Knowledge Declaration
                  </button>
                  <button
                    onClick={() => setActiveTab('sensors')}
                    className={`px-4 py-2 rounded-md text-sm font-medium transition-all ${
                      activeTab === 'sensors'
                        ? 'bg-white text-indigo-600 shadow-sm'
                        : 'text-gray-600 hover:text-gray-900'
                    }`}
                  >
                    ⚙️ Model Declaration I: Sensor Assignment
                  </button>
                  <button
                    onClick={() => {
                      if (isFinalTabEnabled) setActiveTab('final');
                    }}
                    aria-disabled={!isFinalTabEnabled}
                    title={
                      isFinalTabEnabled
                        ? 'Proceed to Property Designation'
                        : 'Complete Sensor Assignment and click "Approve and Continue" to proceed'
                    }
                    className={`px-4 py-2 rounded-md text-sm font-medium transition-all ${
                      activeTab === 'final'
                        ? 'bg-white text-purple-600 shadow-sm'
                        : 'text-gray-600 hover:text-gray-900'
                    } ${!isFinalTabEnabled ? 'opacity-50 cursor-not-allowed pointer-events-none' : ''}`}
                  >
                    Model Declaration II: Property Designation
                  </button>
                </div>
              )}
            </div>
            
            <div className="flex items-center space-x-4">
              <button 
                onClick={async () => {
                  try {
                    // Call backend to reset session data but keep user authenticated
                    await apiFetch(API_ENDPOINTS.resetSession, {
                      method: 'POST',
                    });
                    
                    // Reset local state
                    setBuildState(null);
                    setIsProcessing(false);
                    setActiveTab('graph');
                    
                    // Fetch new session ID
                    const response = await apiFetch(API_ENDPOINTS.whoami);
                    const data = await response.json();
                    setSessionId(data.session_id);
                  } catch (error) {
                    console.error('Error resetting session:', error);
                    // Fallback: just reset local state
                    setBuildState(null);
                    setIsProcessing(false);
                    setActiveTab('graph');
                  }
                }} 
                className="bg-gray-500 text-white hover:bg-gray-600 text-base font-medium transition-colors px-3 py-1 rounded"
              >
                ← New Task
              </button>
              <button 
                onClick={handleLogout}
                className="bg-orange-300 text-white hover:bg-orange-400 text-base font-medium transition-colors px-3 py-1 rounded flex items-center"
              >
                <span className="mr-1">🚪</span>
                Logout
              </button>
            </div>
          </div>
        </div>
      </div>

      <div className="container mx-auto px-4 py-8">
        {/* <div className="text-center mb-8">
          <p className="text-lg text-gray-600">
            AI-Powered Knowledge Graph Generation
          </p>
        </div> */}

        {/* Conditionally render based on active tab */}
        {activeTab === 'graph' ? (
          /* Graph Code Tab Content */
          <div className="grid grid-cols-1 xl:grid-cols-3 gap-6">
            {/* Main Content Area */}
            <div className="xl:col-span-2 space-y-6">
              {/* Chat Interface - Only show if no active task */}
              {!hasActiveTask && (
                <ChatInterface 
                  onSubmit={handleSubmitPrompt} 
                  isProcessing={isProcessing}
                />
              )}
              
              {/* Human Review Interface */}
              {showHumanReview && buildState && (
                <div ref={humanReviewRef} key={`human-review-${buildState.graph_attempt}-${buildState.graph_reviewer_agent_approved}-${buildState.graph_exe_agent_approved}`}>
                  <HumanReviewInterface
                    taskId={sessionId || 'unknown'}
                    buildState={buildState}
                    onApproval={handleHumanApproval}
                  />
                </div>
              )}
              
              {/* Graph Visualization - Shows during process and on completion */}
              {showGraph && (
              <div className="space-y-6">
                {/* Show final completion message only when human approved AND both agents approved */}
                {showResult && (
                  <div className="bg-white/80 backdrop-blur-sm rounded-2xl shadow-xl border border-gray-100 p-6">
                    <h3 className="text-xl font-semibold text-gray-800 mb-4">
                      ✅ Task Completed Successfully!
                    </h3>
                    <div className="bg-green-50 rounded-xl p-4">
                      <h4 className="font-medium text-green-900 mb-2">Final Result</h4>
                      <p className="text-green-800">Task: {buildState.Task_definition}</p>
                      <p className="text-green-700 text-sm mt-1">
                        Completed after {buildState.graph_attempt} attempt(s)
                      </p>
                      <p className="text-green-700 text-sm mt-1">
                        ✅ AI Review: Approved | ✅ Execution: Passed | ✅ Human: Approved
                      </p>
                    </div>
                  </div>
                )}

                
                {/* Show work in progress message during processing */}
                {!showResult && !showIntermediateResult && buildState && (
                  <div className="bg-white/80 backdrop-blur-sm rounded-2xl shadow-xl border border-gray-100 p-6">
                    <h3 className="text-xl font-semibold text-gray-800 mb-4">
                      🔄 Knowledge Declaration loop in progress...
                    </h3>
                    <div className="bg-blue-50 rounded-xl p-4">
                      <h4 className="font-medium text-blue-900 mb-2">Current Draft</h4>
                      <p className="text-blue-800">Task: {buildState.Task_definition}</p>
                      <p className="text-blue-700 text-sm mt-1">
                        Attempt {buildState.graph_attempt} of {buildState.graph_max_attempts}
                      </p>
                      <div className="text-sm mt-2 space-y-1">
                        <p className={buildState.graph_reviewer_agent_approved ? 'text-green-700' : 'text-orange-700'}>
                          {buildState.graph_reviewer_agent_approved ? '✅' : '⏳'} Graph Reviewer Agent: {buildState.graph_reviewer_agent_approved ? 'Approved' : 'Semantic Error'}
                        </p>
                        <p className={buildState.graph_exe_agent_approved ? 'text-green-700' : 'text-orange-700'}>
                          {buildState.graph_exe_agent_approved ? '✅' : '⏳'} Graph Execution Agent: {buildState.graph_exe_agent_approved ? 'Passed' : 'Syntax Error'}
                        </p>
                      </div>
                    </div>
                  </div>
                )}
                
                {/* Graph Visualization Component with Code - Merged View */}
                <GraphVisualization 
                  result={graphResult!} 
                  taskId={buildState?.Task_ID}
                  graphAttempt={buildState?.graph_code_draft?.length || 0}
                  codeHistory={buildState?.graph_code_draft || []}
                />
              </div>
            )}
          </div>

          {/* Live Progress Tab - Back to sidebar */}
          <div className="xl:col-span-1">
            <ProcessMonitor 
              updates={progressUpdates}
              isProcessing={isProcessing}
              buildState={buildState || undefined}
            />
          </div>
        </div>
        ) : activeTab === 'sensors' && buildState ? (
          /* Sensors Tab Content */
          <SensorsWorkflow 
            buildState={buildState}
            sessionId={sessionId || 'unknown'}
            onSensorApproved={handleSensorApproval}
          />
        ) : activeTab === 'final' && buildState && isFinalTabEnabled ? (
          /* Final Feedback Tab Content */
          <FinalFeedbackPage 
            buildState={buildState}
            sessionId={sessionId || 'unknown'}
          />
        ) : null}

        {/* Build Status Section - Full width underneath everything - Only show in Graph tab */}
        {activeTab === 'graph' && buildState && (
          <div className="w-full mt-6">
            <div className="bg-white/90 backdrop-blur-sm rounded-2xl shadow-xl border border-gray-200 p-6">
              <h3 className="text-xl font-semibold text-gray-800 mb-4 flex items-center">
                <span className="mr-3">📊</span>
                Agents Shared Memory Overview
              </h3>
              
              {/* Task Definition Display */}
              <div className="bg-gradient-to-r from-blue-50 to-indigo-50 rounded-lg p-4 border border-blue-200 mb-4">
                <div className="text-sm font-semibold text-blue-800 mb-2">📝 Current Task</div>
                <div className="text-sm text-blue-900 font-medium leading-relaxed">
                  {buildState.Task_definition || 'No task defined'}
                </div>
              </div>

              {/* Full-width Progress Grid */}
              <div className="grid grid-cols-2 md:grid-cols-4 gap-4 text-sm mb-4">
                <div className="bg-gray-50 rounded-lg p-3">
                  <div className="font-medium text-gray-600 mb-1">Attempt</div>
                  <div className="text-gray-800 font-semibold">
                    {buildState.graph_attempt}/{buildState.graph_max_attempts}
                  </div>
                </div>
                
                <div className="bg-gray-50 rounded-lg p-3">
                  <div className="font-medium text-gray-600 mb-1">Code Drafts</div>
                  <div className="text-gray-800 font-semibold">
                    {buildState.graph_code_draft.length}
                  </div>
                </div>
                
                <div className={`rounded-lg p-3 ${buildState.graph_reviewer_agent_approved ? 'bg-green-50' : 'bg-orange-50'}`}>
                  <div className="font-medium text-gray-600 mb-1">AI Review</div>
                  <div className={buildState.graph_reviewer_agent_approved ? 'text-green-800' : 'text-orange-800'}>
                    {buildState.graph_reviewer_agent_approved ? '✅ Approved' : '⏳ Pending'}
                  </div>
                </div>
                
                <div className={`rounded-lg p-3 ${buildState.graph_exe_agent_approved ? 'bg-green-50' : 'bg-red-50'}`}>
                  <div className="font-medium text-gray-600 mb-1">Execution</div>
                  <div className={buildState.graph_exe_agent_approved ? 'text-green-800' : 'text-red-800'}>
                    {buildState.graph_exe_agent_approved ? '✅ Passed' : '❌ Failed'}
                  </div>
                </div>
              </div>

              {/* RAG Examples Section */}
              {buildState.graph_rag_examples.length > 0 && (() => {
                // graph_rag_examples is an interleaved list: [problem1, solution1, problem2, solution2, ...]
                const items = buildState.graph_rag_examples;
                const pairCount = Math.floor(items.length / 2);
                const pairs = Array.from({ length: pairCount }, (_, i) => ({
                  problem: items[2 * i],
                  solution: items[2 * i + 1]
                }));
                const hasOddTail = items.length % 2 === 1;

                return (
                  <div className="bg-purple-50 rounded-lg p-4 border border-purple-100 mb-4">
                    <div className="text-sm font-medium text-purple-800 mb-2 flex items-center">
                      <span className="mr-2">📚</span>
                      RAG Examples Used ({pairCount} example{pairCount !== 1 ? 's' : ''})
                    </div>
                    
                    <details className="group">
                      <summary className="text-sm text-purple-600 cursor-pointer hover:text-purple-800 font-medium list-none flex items-center">
                        <span className="mr-2 group-open:rotate-90 transition-transform">▶</span>
                        View all examples
                      </summary>
                      <div className="mt-3 space-y-3 max-h-60 overflow-y-auto">
                        {pairs.map((pair, idx) => (
                          <div key={idx} className="bg-white rounded-lg p-3 border border-purple-200">
                            <div className="text-sm font-medium text-purple-800 mb-2">
                              Example {idx + 1}
                            </div>
                            <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                              <div>
                                <div className="text-xs font-semibold text-purple-600 mb-1">Task Description</div>
                                <div className="text-sm text-purple-700 font-mono bg-purple-25 p-2 rounded max-h-32 overflow-y-auto whitespace-pre-wrap">
                                  {pair.problem}
                                </div>
                              </div>
                              <div>
                                <div className="text-xs font-semibold text-purple-600 mb-1">Graph Code</div>
                                <div className="text-sm text-purple-700 font-mono bg-purple-25 p-2 rounded max-h-32 overflow-y-auto whitespace-pre-wrap">
                                  {pair.solution}
                                </div>
                              </div>
                            </div>
                          </div>
                        ))}
                        {hasOddTail && (
                          <div className="bg-white rounded-lg p-3 border border-purple-200">
                            <div className="text-sm font-medium text-purple-800 mb-2">
                              Unpaired Reference
                            </div>
                            <div className="text-xs text-purple-600 mb-1">Problem (no matching solution provided)</div>
                            <div className="text-sm text-purple-700 font-mono bg-purple-25 p-2 rounded max-h-32 overflow-y-auto whitespace-pre-wrap">
                              {items[items.length - 1]}
                            </div>
                          </div>
                        )}
                      </div>
                    </details>
                  </div>
                );
              })()}

              {/* Review Notes Section */}
              {(buildState.graph_review_notes.length > 0 || typeof buildState.graph_reviewer_agent_approved === 'boolean') && (() => {
                const notes = buildState.graph_review_notes || [];
                const hasNotes = notes.length > 0;
                const latestRaw = hasNotes ? notes[notes.length - 1] : '';
                const latestDisplay = latestRaw && latestRaw.trim() !== '' ? latestRaw : 'No note';
                const approved = !!buildState.graph_reviewer_agent_approved;
                return (
                  <div className={`rounded-lg p-4 border mb-4 ${approved ? 'bg-green-50 border-green-100' : 'bg-orange-50 border-orange-100'}`}>
                    <div className={`text-sm font-medium mb-2 flex items-center ${approved ? 'text-green-800' : 'text-orange-800'}`}>
                      <span className="mr-2">📝</span>
                      AI Review Notes
                    </div>
                    <div className={`text-sm font-medium ${approved ? 'text-green-800' : 'text-orange-800'}`}>
                      Status: {approved ? '✅ Approved' : '⏳ Pending'}
                    </div>
                    {hasNotes && (
                      <div className={`text-sm italic mt-1 ${approved ? 'text-green-700' : 'text-orange-700'}`}>
                        "{latestDisplay}"
                      </div>
                    )}
                    {hasNotes && (
                      <details className="mt-2 group">
                        <summary className={`text-sm cursor-pointer font-medium ${approved ? 'text-green-600 hover:text-green-800' : 'text-orange-600 hover:text-orange-800'}`}>
                          <span className="mr-1 group-open:rotate-90 transition-transform inline-block">▶</span>
                          View all reviews
                        </summary>
                        <div className="mt-2 space-y-1 max-h-32 overflow-y-auto">
                          {notes.map((note, idx) => {
                            const display = note && note.trim() !== '' ? note : 'No note';
                            return (
                              <p key={idx} className={`text-xs border-l-2 pl-2 ${approved ? 'text-green-700 border-green-300' : 'text-orange-700 border-orange-300'}`}>
                                #{idx + 1}: {display}
                              </p>
                            );
                          })}
                        </div>
                      </details>
                    )}
                  </div>
                );
              })()}

              {/* Execution Notes Section */}
              {(buildState.graph_exe_notes.length > 0 || typeof buildState.graph_exe_agent_approved === 'boolean') && (() => {
                const notes = buildState.graph_exe_notes || [];
                const hasNotes = notes.length > 0;
                const latestRaw = hasNotes ? notes[notes.length - 1] : '';
                const latestDisplay = latestRaw && latestRaw.trim() !== '' ? latestRaw : 'Passed';
                const approved = !!buildState.graph_exe_agent_approved;
                return (
                  <div className={`rounded-lg p-4 border mb-4 ${approved ? 'bg-green-50 border-green-100' : 'bg-red-50 border-red-100'}`}>
                    <div className={`text-sm font-medium mb-2 flex items-center ${approved ? 'text-green-800' : 'text-red-800'}`}>
                      <span className="mr-2">⚡</span>
                      Execution Notes
                    </div>
                    <div className={`text-sm font-medium ${approved ? 'text-green-800' : 'text-red-800'}`}>
                      Status: {approved ? '✅ Passed' : '❌ Failed'}
                    </div>
                    {hasNotes && (
                      <div className={`text-sm italic mt-1 ${approved ? 'text-green-700' : 'text-red-700'}`}>
                        "{latestDisplay}"
                      </div>
                    )}
                    {hasNotes && (
                      <details className="mt-2 group">
                        <summary className={`text-sm cursor-pointer font-medium ${approved ? 'text-green-600 hover:text-green-800' : 'text-red-600 hover:text-red-800'}`}>
                          <span className="mr-1 group-open:rotate-90 transition-transform inline-block">▶</span>
                          View all reviews
                        </summary>
                        <div className="mt-2 space-y-1 max-h-32 overflow-y-auto">
                          {notes.map((note, idx) => {
                            const display = note && note.trim() !== '' ? note : 'Passed';
                            return (
                              <p key={idx} className={`text-xs border-l-2 pl-2 ${approved ? 'text-green-700 border-green-300' : 'text-red-700 border-red-300'}`}>
                                #{idx + 1}: {display}
                              </p>
                            );
                          })}
                        </div>
                      </details>
                    )}
                  </div>
                );
              })()}

              {/* Human Feedback Section */}
              {(() => {
                const rawHuman: any = buildState.graph_human_notes as any;
                const humanNotes: string[] = Array.isArray(rawHuman)
                  ? rawHuman
                  : (rawHuman && typeof rawHuman === 'string' && rawHuman.trim() !== '' ? [rawHuman] : []);

                if (humanNotes.length === 0) return null;

                const latestHuman = humanNotes[humanNotes.length - 1];

                return (
                  <div className="bg-pink-50 rounded-lg p-4 border border-pink-100">
                    <div className="text-sm font-medium text-pink-800 mb-2 flex items-center">
                      <span className="mr-2">👤</span>
                      Human Feedback
                    </div>
                    <div className="text-sm text-pink-700 italic">
                      "{latestHuman}"
                    </div>
                    <div className="text-sm text-pink-600 mt-2">
                      Status: {buildState.graph_human_approved ? '✅ Approved' : '🔄 Needs Revision'}
                    </div>
                    {humanNotes.length > 1 && (
                      <details className="mt-2 group">
                        <summary className="text-sm text-pink-600 cursor-pointer hover:text-pink-800 font-medium">
                          <span className="mr-1 group-open:rotate-90 transition-transform inline-block">▶</span>
                          View all reviews
                        </summary>
                        <div className="mt-2 space-y-1 max-h-32 overflow-y-auto">
                          {humanNotes.slice(0, -1).reverse().map((note, idx) => (
                            <p key={idx} className="text-xs text-pink-700 border-l-2 border-pink-300 pl-2">
                              #{humanNotes.length - idx - 1}: {note}
                            </p>
                          ))}
                        </div>
                      </details>
                    )}
                  </div>
                );
              })()}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}