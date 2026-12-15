{-# LANGUAGE GADTs #-}
{-# LANGUAGE KindSignatures #-}
{-# LANGUAGE PatternSynonyms #-}
{-# LANGUAGE PolyKinds #-}
{-# LANGUAGE ScopedTypeVariables #-}
-- |
-- Module      : Type.Reflection
-- Description : Type-indexed type representations
-- License     : BSD-3-Clause
--
-- base's type-indexed 'TypeRep': inspecting a representation ('Con'',
-- 'App', 'Fun', 'typeRepTyCon', 'typeRepKind'), comparing two
-- ('eqTypeRep'), and hiding the index ('SomeTypeRep').
--
-- = Differences from base
--
-- 'typeRep' is not supported: bhc has no 'Typeable' evidence to build a
-- representation from, and calling it is an error. Representations built
-- with "Type.Reflection.Unsafe" work. 'typeRepKind' answers @Type@ for every
-- representation.
module Type.Reflection
  ( -- * Type representations
    typeRep
  , typeOf
  , typeRepTyCon
  , typeRepKind
  , splitApps
  , eqTypeRep
  , (:~~:) (..)
  , TypeRep (Con', App, Fun)
  , pattern Con
    -- * Hidden indices
  , SomeTypeRep (..)
  , someTypeRep
  , someTypeRepTyCon
    -- * Type constructors
  , TyCon
  , tyConPackage
  , tyConModule
  , tyConName
  ) where

import Data.Typeable (Typeable)
import Unsafe.Coerce (unsafeCoerce)

import GHC.RuntimeRep (Levity (..), RuntimeRep (..))
import Type.Reflection.Unsafe

-- | Kind-heterogeneous propositional equality: @a :~~: b@ holds only when
-- @a@ and @b@ are the same type.
data a :~~: b where
  HRefl :: a :~~: a

-- | A type constructor, without its kind arguments.
pattern Con :: TyCon -> TypeRep a
pattern Con con <- Con' con _

-- | Not supported by bhc (see the module documentation): an error.
typeRep :: forall a. Typeable a => TypeRep a
typeRep = error "Type.Reflection.typeRep: bhc has no Typeable evidence"

-- | Not supported by bhc: an error, as 'typeRep'.
typeOf :: Typeable a => a -> TypeRep a
typeOf _ = typeRep

-- | The type constructor at the head of a representation.
typeRepTyCon :: TypeRep a -> TyCon
typeRepTyCon (Con' tc _) = tc
typeRepTyCon (App f _) = typeRepTyCon f
typeRepTyCon (Fun _ _) = funTyCon

-- | The kind of a representation; @Type@ for all of them in bhc.
typeRepKind :: TypeRep (a :: k) -> TypeRep k
typeRepKind _ = Con' typeTyCon []

-- | The head constructor and its arguments.
splitApps :: TypeRep a -> (TyCon, [SomeTypeRep])
splitApps = go []
  where
    go :: [SomeTypeRep] -> TypeRep x -> (TyCon, [SomeTypeRep])
    go acc (App f x) = go (SomeTypeRep x : acc) f
    go acc (Con' tc _) = (tc, acc)
    go acc (Fun a r) = (funTyCon, SomeTypeRep a : SomeTypeRep r : acc)

-- | Structural equality of two representations.
sameRep :: TypeRep a -> TypeRep b -> Bool
sameRep (Con' c ks) (Con' d ls) = c == d && sameReps ks ls
sameRep (App f x) (App g y) = sameRep f g && sameRep x y
sameRep (Fun a r) (Fun b s) = sameRep a b && sameRep r s
sameRep _ _ = False

sameReps :: [SomeTypeRep] -> [SomeTypeRep] -> Bool
sameReps [] [] = True
sameReps (SomeTypeRep a : as) (SomeTypeRep b : bs) = sameRep a b && sameReps as bs
sameReps _ _ = False

-- | @Just HRefl@ when the two representations are of the same type.
eqTypeRep :: TypeRep a -> TypeRep b -> Maybe (a :~~: b)
eqTypeRep a b
  | sameRep a b = Just (unsafeCoerce HRefl)
  | otherwise = Nothing

-- | Not supported by bhc: an error, as 'typeRep'.
someTypeRep :: forall proxy a. Typeable a => proxy a -> SomeTypeRep
someTypeRep _ = SomeTypeRep (typeRep :: TypeRep a)

-- | The head constructor of a hidden representation.
someTypeRepTyCon :: SomeTypeRep -> TyCon
someTypeRepTyCon (SomeTypeRep r) = typeRepTyCon r

instance Eq SomeTypeRep where
  SomeTypeRep a == SomeTypeRep b = sameRep a b

instance Show (TypeRep a) where
  showsPrec = showsRep

instance Show SomeTypeRep where
  showsPrec d (SomeTypeRep r) = showsRep d r

showsRep :: Int -> TypeRep x -> ShowS
showsRep _ (Con' tc _) = showString (tyConName tc)
showsRep d (App f x) =
  showParen (d > 9) (showsRep 9 f . showChar ' ' . showsRep 10 x)
showsRep d (Fun a r) =
  showParen (d > 8) (showsRep 9 a . showString " -> " . showsRep 8 r)

typeTyCon :: TyCon
typeTyCon = mkTyCon "ghc-prim" "GHC.Types" "Type" 0 (KindRepTYPE (BoxedRep Lifted))

funTyCon :: TyCon
funTyCon = mkTyCon "ghc-prim" "GHC.Prim" "FUN" 0 (KindRepTYPE (BoxedRep Lifted))
