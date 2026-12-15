-- |
-- Module      : Control.Exception.Masking
-- Description : Control.Exception's MaskingState
-- License     : BSD-3-Clause
--
-- An import of @Control.Exception@ also imports these (the companion
-- imports of @bhc-lower@), so a masking state can be matched and shown.
module Control.Exception.Masking
  ( MaskingState (..)
  , getMaskingState
  ) where

-- The runtime's masking state: 0 unmasked, 1 interruptible, 2
-- uninterruptible.
foreign import ccall unsafe "bhc_get_masking_state" c_maskingState :: IO Int

-- | Whether asynchronous exceptions are delivered to the current thread.
data MaskingState
  = Unmasked
  -- ^ They are delivered at once.
  | MaskedInterruptible
  -- ^ Only while the thread is blocked ('mask').
  | MaskedUninterruptible
  -- ^ Not at all ('uninterruptibleMask').
  deriving (Eq, Ord, Show)

-- | The current thread's masking state.
getMaskingState :: IO MaskingState
getMaskingState = fmap toState c_maskingState
  where
    toState 0 = Unmasked
    toState 1 = MaskedInterruptible
    toState _ = MaskedUninterruptible
