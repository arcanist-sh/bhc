-- |
-- Module      : Control.Concurrent.Capabilities
-- Description : Control.Concurrent's capabilities and bound threads
-- License     : BSD-3-Clause
--
-- An import of @Control.Concurrent@ or @GHC.Conc@ also imports this (the
-- companion imports of @bhc-lower@). bhc runs a program's Haskell threads on
-- one OS thread, so these answer as GHC's non-threaded runtime does.
module Control.Concurrent.Capabilities
  ( getNumCapabilities
  , setNumCapabilities
  , getNumProcessors
  , threadCapability
  , rtsSupportsBoundThreads
  ) where

import Control.Concurrent (ThreadId)

-- | The number of Haskell threads that can run at once: 1.
getNumCapabilities :: IO Int
getNumCapabilities = return 1

-- | Ignored: there is one capability.
setNumCapabilities :: Int -> IO ()
setNumCapabilities _ = return ()

-- | The processors the runtime uses: 1, whatever the machine has.
getNumProcessors :: IO Int
getNumProcessors = return 1

-- | The capability a thread runs on, and whether it is pinned there.
threadCapability :: ThreadId -> IO (Int, Bool)
threadCapability _ = return (0, False)

-- | Whether @forkOS@ gives a thread its own OS thread.
rtsSupportsBoundThreads :: Bool
rtsSupportsBoundThreads = False
