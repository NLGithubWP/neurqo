SELECT COUNT(*) FROM votes as v, posts as p, users as u WHERE v.UserId = u.Id AND p.OwnerUserId = u.Id AND p.CreationDate<='2011-03-07 11:03:29'::timestamp AND p.PostTypeId=1 AND u.Views>=2;
