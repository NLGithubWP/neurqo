SELECT COUNT(*) FROM votes as v, posts as p, users as u WHERE v.UserId = u.Id AND p.OwnerUserId = u.Id AND p.CreationDate<='2013-02-04 21:43:34'::timestamp AND p.PostTypeId=1 AND u.Views>=2;
