{-# LANGUAGE MagicHash #-}
{-# LANGUAGE ScopedTypeVariables #-}
-- |
-- Module      : Data.Typeable.Rep
-- Description : Data.Typeable's type representations
-- License     : BSD-3-Clause
--
-- 'TypeRep', 'typeOf' and 'typeRep' of @Data.Typeable@. bhc builds
-- @Data.Typeable@ into the compiler; an import of it (or of @Data.Data@) also
-- imports these names from here (the companion imports of @bhc-lower@).
--
-- = Representation
--
-- A 'Typeable' dictionary is the type's structure as a string, which the
-- compiler builds (@hir-to-core@'s @typeable_rep@): a type constructor is
-- its name and an application @f x@ is @{f x}@, so @Maybe [Char]@ is
-- @{Maybe {[] Char}}@. Two types are equal exactly when their strings are,
-- and 'Show' renders one as GHC does (@Maybe [Char]@, @Int -> Int@,
-- @Proxy * Int@).
--
-- = Differences from base
--
-- The 'Ord' instance orders by that string, not by fingerprint. A
-- kind-polymorphic constructor other than @Proxy@ is shown without its kind
-- arguments.
module Data.Typeable.Rep
  ( TypeRep
  , typeOf
  , typeRep
  , showsTypeRep
  , typeRepArgs
  , typeRepTyCon
  , splitTyConApp
  , rnfTypeRep
  , TyCon
  , tyConName
  ) where

import Data.Typeable (Typeable)

-- | A type's representation (see the module documentation).
newtype TypeRep = TypeRep String
  deriving (Eq, Ord)

-- | A type constructor, by its name.
newtype TyCon = TyCon String
  deriving (Eq, Ord)

instance Show TypeRep where
  showsPrec d (TypeRep encoded) = showsRep d (decode encoded)

instance Show TyCon where
  showsPrec _ (TyCon name) = showString (shownName name)

-- | The representation of the type of a value; the value is not evaluated.
--
-- >>> typeOf (Just 'c')
-- Maybe Char
typeOf :: forall a. Typeable a => a -> TypeRep
typeOf x = TypeRep (typeRepOf# x)

-- | The representation of the type a proxy is for.
--
-- >>> typeRep (Proxy :: Proxy (Either Int))
-- Either Int
typeRep :: forall proxy a. Typeable a => proxy a -> TypeRep
typeRep p = TypeRep (typeRepProxy# p)

-- | The compiler replaces each use with the representation of the
-- argument's type, read from the 'Typeable' dictionary in scope.
typeRepOf# :: a -> String
typeRepOf# _ = error "Data.Typeable.typeOf: no Typeable dictionary"

-- | The compiler replaces each use with the representation of the type the
-- proxy is for, read from the 'Typeable' dictionary in scope.
typeRepProxy# :: proxy a -> String
typeRepProxy# _ = error "Data.Typeable.typeRep: no Typeable dictionary"

-- | 'shows' for a 'TypeRep'.
showsTypeRep :: TypeRep -> ShowS
showsTypeRep rep = showsPrec 0 rep

-- | The type arguments: @[Int]@ for @Maybe Int@.
typeRepArgs :: TypeRep -> [TypeRep]
typeRepArgs rep = snd (splitTyConApp rep)

-- | The type constructor: @Maybe@ for @Maybe Int@.
typeRepTyCon :: TypeRep -> TyCon
typeRepTyCon rep = fst (splitTyConApp rep)

-- | The type constructor and its arguments.
splitTyConApp :: TypeRep -> (TyCon, [TypeRep])
splitTyConApp (TypeRep encoded) = case spine (decode encoded) of
  (name, args) -> (TyCon name, map (TypeRep . encode) args)

-- | Evaluate a 'TypeRep' fully.
rnfTypeRep :: TypeRep -> ()
rnfTypeRep (TypeRep encoded) = foldr seq () encoded

-- | A type constructor's name: @Maybe@, @[]@, @(,)@.
tyConName :: TyCon -> String
tyConName (TyCon name) = shownName name

-- ------------------------------------------------------------
-- The encoding
-- ------------------------------------------------------------

-- | A decoded representation: a constructor or an application.
data Rep = RCon String | RApp Rep Rep

decode :: String -> Rep
decode encoded = fst (parse encoded)

-- | One representation off the front, and what is left after it.
parse :: String -> (Rep, String)
parse ('{' : rest) =
  let (f, afterF) = parse rest
      (x, afterX) = parse (drop 1 afterF)
   in (RApp f x, drop 1 afterX)
parse rest =
  let (name, after) = break (\c -> c == ' ' || c == '}') rest
   in (RCon name, after)

encode :: Rep -> String
encode (RCon name) = name
encode (RApp f x) = "{" ++ encode f ++ " " ++ encode x ++ "}"

-- | The constructor at the head of an application and its arguments.
spine :: Rep -> (String, [Rep])
spine rep = go rep []
  where
    go (RApp f x) args = go f (x : args)
    go (RCon name) args = (name, args)

-- | How a constructor's name is shown: a kind written without spaces in the
-- encoding gets them back.
shownName :: String -> String
shownName "(*->*)" = "(* -> *)"
shownName name = name

-- | The number of components of a tuple constructor (@(,,)@ is 3), or 0.
tupleArity :: String -> Int
tupleArity ('(' : rest@(',' : _)) = length (takeWhile (== ',') rest) + 1
tupleArity _ = 0

-- | Show a representation at precedence @d@, as GHC's @showTypeable@.
showsRep :: Int -> Rep -> ShowS
showsRep d rep = case spine rep of
  ("[]", [x]) -> showChar '[' . showsRep 0 x . showChar ']'
  ("->", [a, r]) ->
    showParen (d > 8) (showsRep 9 a . showString " -> " . showsRep 8 r)
  (name, args)
    | tupleArity name > 0 && tupleArity name == length args ->
        showChar '(' . commaSeparated args . showChar ')'
  (name, []) -> showString (shownName name)
  (name, args) ->
    showParen (d > 9) (showString (shownName name) . foldr (\a k -> showChar ' ' . showsRep 10 a . k) id args)

commaSeparated :: [Rep] -> ShowS
commaSeparated [] = id
commaSeparated [x] = showsRep 0 x
commaSeparated (x : xs) = showsRep 0 x . showChar ',' . commaSeparated xs
