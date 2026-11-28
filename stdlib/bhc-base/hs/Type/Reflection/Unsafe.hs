{-# LANGUAGE GADTs #-}
{-# LANGUAGE KindSignatures #-}
{-# LANGUAGE PolyKinds #-}
-- |
-- Module      : Type.Reflection.Unsafe
-- Description : Constructing type representations directly
-- License     : BSD-3-Clause
--
-- The representation behind "Type.Reflection": 'TyCon' with its kind
-- information, 'KindRep', and the unchecked constructors 'mkTrCon' and
-- 'mkTrApp'.
module Type.Reflection.Unsafe
  ( TypeRep (..)
  , SomeTypeRep (..)
  , TyCon (..)
  , KindRep (..)
  , KindBndr
  , TypeLitSort (..)
  , mkTyCon
  , mkTrCon
  , mkTrApp
  , tyConKindArgs
  , tyConKindRep
  ) where

import GHC.RuntimeRep (RuntimeRep (..))

-- | A type constructor: where it is defined, and its kind.
data TyCon = TyCon
  { tyConPackage :: String
    -- ^ The package defining it.
  , tyConModule :: String
    -- ^ The module defining it.
  , tyConName :: String
    -- ^ Its name.
  , tyConKindArgsField :: Int
  , tyConKindRepField :: KindRep
  }

instance Eq TyCon where
  a == b =
    tyConPackage a == tyConPackage b
      && tyConModule a == tyConModule b
      && tyConName a == tyConName b

instance Show TyCon where
  showsPrec _ tc = showString (tyConName tc)

-- | A kind variable's index.
type KindBndr = Int

-- | The kind of a type constructor, in terms of its kind arguments.
data KindRep
  = KindRepTyConApp TyCon [KindRep]
  | KindRepVar !KindBndr
  | KindRepApp KindRep KindRep
  | KindRepFun KindRep KindRep
  | KindRepTYPE !RuntimeRep
  | KindRepTypeLit TypeLitSort String

-- | The sort of a type-level literal.
data TypeLitSort = TypeLitSymbol | TypeLitNat | TypeLitChar
  deriving (Eq, Show)

-- | A representation of the type @a@: a constructor applied to kind
-- arguments, or an application, or a function type.
--
-- 'Con'', 'App' and 'Fun' are base's pattern synonyms; here they are the
-- constructors, since bhc cannot import a pattern synonym whose
-- constructor is not its type's first.
data TypeRep (a :: k) where
  Con' :: TyCon -> [SomeTypeRep] -> TypeRep a
  App :: TypeRep f -> TypeRep x -> TypeRep a
  Fun :: TypeRep arg -> TypeRep res -> TypeRep a

-- | A type representation with its type hidden.
data SomeTypeRep where
  SomeTypeRep :: TypeRep a -> SomeTypeRep

-- | A type constructor from its package, module, name, number of kind
-- arguments and kind.
mkTyCon :: String -> String -> String -> Int -> KindRep -> TyCon
mkTyCon = TyCon

-- | How many kind arguments the constructor takes.
tyConKindArgs :: TyCon -> Int
tyConKindArgs = tyConKindArgsField

-- | The constructor's kind.
tyConKindRep :: TyCon -> KindRep
tyConKindRep = tyConKindRepField

-- | A constructor applied to its kind arguments. Unchecked.
mkTrCon :: TyCon -> [SomeTypeRep] -> TypeRep a
mkTrCon = Con'

-- | An application. Unchecked: the kinds are not compared.
mkTrApp :: TypeRep a -> TypeRep b -> TypeRep c
mkTrApp = App
