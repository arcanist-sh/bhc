-- |
-- Module      : Control.Concurrent.Yield
-- Description : Control.Concurrent's yield
-- License     : BSD-3-Clause
--
-- An import of @Control.Concurrent@ also imports this (the companion
-- imports of @bhc-lower@).
module Control.Concurrent.Yield
  ( yield
  ) where

import Control.Concurrent (threadDelay)

-- | Let the other runnable threads run before this one continues. bhc's
-- scheduler parks a thread that sleeps and resumes it in turn, so a delay
-- of zero is a yield.
yield :: IO ()
yield = threadDelay 0
