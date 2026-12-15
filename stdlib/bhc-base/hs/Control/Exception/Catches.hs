{-# LANGUAGE ExistentialQuantification #-}
-- |
-- Module      : Control.Exception.Catches
-- Description : Control.Exception's Handler and catches
-- License     : BSD-3-Clause
--
-- An import of @Control.Exception@ also imports this (the companion
-- imports of @bhc-lower@).
module Control.Exception.Catches
  ( Handler (..)
  , catches
  ) where

import Control.Exception

-- | A handler for exceptions of one type, for 'catches'.
data Handler a = forall e. Exception e => Handler (e -> IO a)

instance Functor Handler where
  fmap f (Handler h) = Handler (fmap f . h)

-- | Run an action, handling an exception it throws with the first of the
-- handlers whose type matches it; an exception no handler matches is
-- rethrown.
catches :: IO a -> [Handler a] -> IO a
catches io handlers = io `catch` catchesHandler handlers

catchesHandler :: [Handler a] -> SomeException -> IO a
catchesHandler handlers e = foldr tryHandler (throwIO e) handlers
  where
    tryHandler (Handler handler) rest = case fromException e of
      Just e' -> handler e'
      Nothing -> rest
