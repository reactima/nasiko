import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it } from 'vitest'
import { emptyTurn } from '../a2aReducer'
import type { LiveTurn } from '../turnRegistry'
import { Waiting } from './TurnView'

function liveWithActivity(activity: string[]): LiveTurn {
  return {
    id: 't1',
    sessionId: 's1',
    agentId: null,
    userText: 'dry run a job',
    userMessageId: 'u1',
    phase: 'streaming',
    state: { ...emptyTurn(), activity },
    startedAt: 0,
    idle: false,
    stopped: false,
    finalized: false,
    error: null,
    saved: null,
    pendingSave: null,
    frames: [],
    chatMode: 'direct',
    operation: 'send',
    attempt: 'send',
  }
}

describe('Waiting progress', () => {
  it('shows the latest field action and expandable incremental history', async () => {
    const activity = [
      'Opening the application',
      'Filling field: "Name"',
      'Filling field: "Country"',
    ]
    render(<Waiting live={liveWithActivity(activity)} agentName="job-application-agent" now={0} />)

    expect(screen.getByTestId('latest-progress')).toHaveTextContent('Filling field: "Country"')
    expect(screen.getByText('Waiting for job-application-agent…')).toBeInTheDocument()
    const history = screen.getByText('Progress history · 3').closest('details')
    expect(history).not.toBeNull()
    expect(history).not.toHaveAttribute('open')

    await userEvent.click(screen.getByText('Progress history · 3'))
    expect(history).toHaveAttribute('open')
    const items = history!.querySelectorAll('li')
    expect(items[0]).toHaveTextContent('Filling field: "Country"')
    expect(items[2]).toHaveTextContent('Opening the application')
  })
})
