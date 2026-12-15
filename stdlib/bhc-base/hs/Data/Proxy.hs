{-# LANGUAGE PolyKinds #-}
-- |
-- Module      : Data.Proxy
-- Description : A value standing for a type
-- License     : BSD-3-Clause
module Data.Proxy
  ( Proxy (..)
  , asProxyTypeOf
  , KProxy (..)
  ) where

-- | A value of no runtime content that carries the type @t@.
data Proxy t = Proxy
  deriving (Eq, Ord, Show)

-- | 'const' restricted to the proxy's type.
asProxyTypeOf :: a -> proxy a -> a
asProxyTypeOf = const

-- | A proxy for a kind.
data KProxy t = KProxy
